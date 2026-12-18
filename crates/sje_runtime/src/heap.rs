//! Contiguous slab heap, string interner, closures, collections, and mark-and-sweep GC.

use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};
use sje_value::{
    ArrId, ErrId, FuncId, JsValue, MapId, NativeFnId, ObjId, SetId, StrId, SymId, simd_str,
};
use smallvec::SmallVec;

use crate::{
    error::JsResult,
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

/// Heap-allocated JavaScript string with cached ASCII flag and hash.
#[derive(Clone, Debug)]
pub struct JsString {
    pub data: String,
    pub is_ascii: bool,
    pub hash: u64,
    pub interned: bool,
}

impl JsString {
    #[inline]
    pub fn new(data: String, interned: bool) -> Self {
        let is_ascii = simd_str::is_ascii(data.as_bytes());
        let hash = hash_bytes(data.as_bytes());
        Self {
            data,
            is_ascii,
            hash,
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

/// Heap-allocated JavaScript object backed by a hidden-class `Shape`.
#[derive(Clone, Debug)]
pub struct JsObject {
    pub shape_id: u32,
    pub slots: Vec<JsValue>,
    pub prototype: Option<ObjId>,
    pub dict: Option<FxHashMap<StrId, JsValue>>,
    pub dict_order: Option<Vec<StrId>>,
    pub frozen: bool,
    pub constructor_tag: Option<JsValue>,
}

impl JsObject {
    #[inline]
    pub fn new(prototype: Option<ObjId>) -> Self {
        Self {
            shape_id: ShapeTable::EMPTY_SHAPE_ID,
            slots: Vec::new(),
            prototype,
            dict: None,
            dict_order: None,
            frozen: false,
            constructor_tag: None,
        }
    }

    #[inline]
    pub fn with_capacity(prototype: Option<ObjId>, cap: usize) -> Self {
        Self {
            shape_id: ShapeTable::EMPTY_SHAPE_ID,
            slots: Vec::with_capacity(cap),
            prototype,
            dict: None,
            dict_order: None,
            frozen: false,
            constructor_tag: None,
        }
    }
}

/// Heap-allocated dense JavaScript array.
#[derive(Clone, Debug)]
pub struct JsArray {
    pub elements: Vec<JsValue>,
    pub extra_props: Option<ObjId>,
}

impl JsArray {
    #[inline]
    pub fn new(elements: Vec<JsValue>) -> Self {
        Self {
            elements,
            extra_props: None,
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
    pub bound_this: Option<JsValue>,
    pub is_arrow: bool,
    pub extra_props: Option<ObjId>,
}

/// Hashable key implementing ECMAScript `SameValueZero` for `Map` and `Set`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CollectionKey {
    Raw(u64),
    Str(String),
}

/// Heap-allocated insertion-ordered JavaScript `Map`.
#[derive(Clone, Debug, Default)]
pub struct JsMap {
    pub entries: Vec<Option<(JsValue, JsValue)>>,
    pub index: FxHashMap<CollectionKey, usize>,
    pub len: usize,
}

/// Heap-allocated insertion-ordered JavaScript `Set`.
#[derive(Clone, Debug, Default)]
pub struct JsSet {
    pub entries: Vec<Option<JsValue>>,
    pub index: FxHashMap<CollectionKey, usize>,
    pub len: usize,
}

/// Heap-allocated JavaScript `Error` object.
#[derive(Clone, Debug)]
pub struct JsErrorObj {
    pub name: StrId,
    pub message: StrId,
    pub stack: Vec<String>,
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

/// Built-in prototype object handles.
#[derive(Clone, Copy, Debug)]
pub struct BuiltinPrototypes {
    pub object_proto: ObjId,
    pub array_proto: ObjId,
    pub string_proto: ObjId,
    pub number_proto: ObjId,
    pub function_proto: ObjId,
    pub map_proto: ObjId,
    pub set_proto: ObjId,
    pub error_proto: ObjId,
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

    pub well_known: WellKnownStrings,
    pub protos: BuiltinPrototypes,
    pub global_obj: ObjId,
    pub globals: FxHashMap<StrId, JsValue>,

    /// Built-in method dispatch tables for fast primitive/collection method lookup.
    pub array_methods: FxHashMap<StrId, NativeFnId>,
    pub string_methods: FxHashMap<StrId, NativeFnId>,
    pub number_methods: FxHashMap<StrId, NativeFnId>,
    pub map_methods: FxHashMap<StrId, NativeFnId>,
    pub set_methods: FxHashMap<StrId, NativeFnId>,
    pub function_methods: FxHashMap<StrId, NativeFnId>,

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
        let mut fast_objects = Vec::with_capacity(256);
        let mut alloc_proto = |proto: Option<ObjId>| -> ObjId {
            let id = ObjId(objects.len() as u32);
            let obj = JsObject::new(proto);
            fast_objects.push(FastObjectView {
                slots: core::ptr::null_mut(),
                shape_id: obj.shape_id,
                flags: 0,
            });
            objects.push(Some(obj));
            id
        };

        let object_proto = alloc_proto(None);
        let array_proto = alloc_proto(Some(object_proto));
        let string_proto = alloc_proto(Some(object_proto));
        let number_proto = alloc_proto(Some(object_proto));
        let function_proto = alloc_proto(Some(object_proto));
        let map_proto = alloc_proto(Some(object_proto));
        let set_proto = alloc_proto(Some(object_proto));
        let error_proto = alloc_proto(Some(object_proto));
        let global_obj = alloc_proto(Some(object_proto));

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
            symbols: Vec::new(),
            well_known,
            protos: BuiltinPrototypes {
                object_proto,
                array_proto,
                string_proto,
                number_proto,
                function_proto,
                map_proto,
                set_proto,
                error_proto,
            },
            global_obj,
            globals: FxHashMap::default(),
            array_methods: FxHashMap::default(),
            string_methods: FxHashMap::default(),
            number_methods: FxHashMap::default(),
            map_methods: FxHashMap::default(),
            set_methods: FxHashMap::default(),
            function_methods: FxHashMap::default(),
            captured_output: None,
            timers: FxHashMap::default(),
            start_time: Instant::now(),
            rng_state: 0x9E37_79B9_7F4A_7C15,
            alloc_since_gc: 0,
            gc_threshold: 100_000,
            gc_collections: 0,
        }
    }

    /// Enables capturing `console.log` output into memory instead of stdout.
    pub fn enable_output_capture(&mut self) {
        self.captured_output = Some(Vec::new());
    }

    /// Returns captured console output lines if capture is enabled.
    pub fn captured_output(&self) -> &[String] {
        self.captured_output.as_deref().unwrap_or(&[])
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

    /// Allocates a runtime string. Short strings (`<= 16` bytes) are interned to
    /// maximize pointer equality and reduce heap churn.
    #[inline]
    pub fn alloc_string(&mut self, s: String) -> StrId {
        if s.is_empty() {
            return self.well_known.empty;
        }
        if s.len() <= 16 {
            if let Some(&id) = self.intern_map.get(s.as_str()) {
                return id;
            }
            let id = self.alloc_string_raw(JsString::new(s.clone(), true));
            self.intern_map.insert(s, id);
            return id;
        }
        self.alloc_string_raw(JsString::new(s, false))
    }

    /// Allocates a runtime string when ASCII status is already known.
    #[inline]
    pub fn alloc_string_with_ascii(&mut self, s: String, is_ascii: bool) -> StrId {
        if s.is_empty() {
            return self.well_known.empty;
        }
        if s.len() <= 16 {
            if let Some(&id) = self.intern_map.get(s.as_str()) {
                return id;
            }
            let hash = hash_bytes(s.as_bytes());
            let id = self.alloc_string_raw(JsString {
                data: s.clone(),
                is_ascii,
                hash,
                interned: true,
            });
            self.intern_map.insert(s, id);
            return id;
        }
        let hash = hash_bytes(s.as_bytes());
        self.alloc_string_raw(JsString {
            data: s,
            is_ascii,
            hash,
            interned: false,
        })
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

    /// Fast string equality checking `StrId` identity, cached hash, length, then bytes.
    #[inline]
    pub fn strings_eq(&self, a: StrId, b: StrId) -> bool {
        if a == b {
            return true;
        }
        let sa = self.get_string(a);
        let sb = self.get_string(b);
        sa.hash == sb.hash && sa.data.len() == sb.data.len() && sa.data == sb.data
    }

    /// Allocates a new plain object inheriting from `Object.prototype`.
    #[inline]
    pub fn alloc_object(&mut self) -> ObjId {
        self.alloc_object_with_proto(Some(self.protos.object_proto))
    }

    /// Allocates a new object with an explicit prototype.
    #[inline]
    pub fn alloc_object_with_proto(&mut self, prototype: Option<ObjId>) -> ObjId {
        self.alloc_since_gc += 1;
        let obj = JsObject::new(prototype);
        let view = FastObjectView {
            slots: obj.slots.as_ptr() as *mut u64,
            shape_id: obj.shape_id,
            flags: 0,
        };
        if let Some(slot) = self.free_objects.pop() {
            self.objects[slot as usize] = Some(obj);
            self.fast_objects[slot as usize] = view;
            ObjId(slot)
        } else {
            let id = ObjId(self.objects.len() as u32);
            self.objects.push(Some(obj));
            self.fast_objects.push(view);
            id
        }
    }

    /// Allocates a new object pre-sized for `cap` properties.
    #[inline]
    pub fn alloc_object_with_capacity(&mut self, cap: usize) -> ObjId {
        self.alloc_since_gc += 1;
        let obj = JsObject::with_capacity(Some(self.protos.object_proto), cap);
        let view = FastObjectView {
            slots: obj.slots.as_ptr() as *mut u64,
            shape_id: obj.shape_id,
            flags: 0,
        };
        if let Some(slot) = self.free_objects.pop() {
            self.objects[slot as usize] = Some(obj);
            self.fast_objects[slot as usize] = view;
            ObjId(slot)
        } else {
            let id = ObjId(self.objects.len() as u32);
            self.objects.push(Some(obj));
            self.fast_objects.push(view);
            id
        }
    }

    /// Refreshes `fast_objects[id]` after any layout, shape, or freeze change.
    #[inline(always)]
    pub fn sync_object_view(&mut self, id: ObjId) {
        let idx = id.index();
        self.fast_objects[idx] = match &mut self.objects[idx] {
            Some(obj) => FastObjectView {
                slots: obj.slots.as_mut_ptr() as *mut u64,
                shape_id: obj.shape_id,
                flags: u32::from(obj.dict.is_some() || obj.frozen),
            },
            None => FastObjectView::default(),
        };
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
            Some(arr) => FastArrayView {
                data: arr.elements.as_mut_ptr() as *mut u64,
                len: arr.elements.len(),
            },
            None => FastArrayView::default(),
        };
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
        });
        id
    }

    #[inline(always)]
    pub fn native_fn(&self, id: NativeFnId) -> NativeFnEntry {
        self.native_fns[id.index()]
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

    /// Defines a global binding both in the fast global map and on `globalThis`.
    pub fn set_global(&mut self, name: &str, value: JsValue) {
        let key = self.intern(name);
        self.globals.insert(key, value);
        self.set_object_prop(self.global_obj, key, value);
    }

    /// Sets a global binding by interned key.
    #[inline]
    pub fn set_global_by_id(&mut self, key: StrId, value: JsValue) {
        self.globals.insert(key, value);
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

    /// Reads an own property from `obj_id` using a monomorphic inline cache.
    #[inline(always)]
    pub fn get_object_prop_ic(&self, obj_id: ObjId, key: StrId, ic: &mut ShapeIc) -> JsValue {
        let obj = self.get_object(obj_id);
        if obj.shape_id == ic.shape_id && obj.dict.is_none() {
            return obj.slots[ic.slot as usize];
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
            if let Some(dict) = &obj.dict {
                if let Some(&val) = dict.get(&key) {
                    return val;
                }
            } else if let Some(slot) = self.shapes.lookup_slot(obj.shape_id, key) {
                if is_own && let Some(cache) = ic {
                    cache.shape_id = obj.shape_id;
                    cache.slot = slot;
                }
                return obj.slots[slot as usize];
            }
            cur = obj.prototype;
            is_own = false;
        }
        JsValue::UNDEFINED
    }

    /// Returns `true` if `obj_id` has an own property named `key`.
    pub fn has_own_object_prop(&self, obj_id: ObjId, key: StrId) -> bool {
        let obj = self.get_object(obj_id);
        if let Some(dict) = &obj.dict {
            dict.contains_key(&key)
        } else {
            self.shapes.lookup_slot(obj.shape_id, key).is_some()
        }
    }

    /// Returns `true` if `obj_id` or any prototype in its chain has `key`.
    pub fn has_object_prop(&self, obj_id: ObjId, key: StrId) -> bool {
        let mut cur = Some(obj_id);
        while let Some(oid) = cur {
            if self.has_own_object_prop(oid, key) {
                return true;
            }
            cur = self.get_object(oid).prototype;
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
        if obj.shape_id == ic.shape_id && obj.dict.is_none() && !obj.frozen {
            obj.slots[ic.slot as usize] = value;
            return;
        }
        self.set_object_prop_slow(obj_id, key, value, Some(ic));
    }

    /// Writes an own property on `obj_id`, transitioning its hidden class if needed.
    #[inline]
    pub fn set_object_prop(&mut self, obj_id: ObjId, key: StrId, value: JsValue) {
        self.set_object_prop_slow(obj_id, key, value, None);
    }

    fn set_object_prop_slow(
        &mut self,
        obj_id: ObjId,
        key: StrId,
        value: JsValue,
        ic: Option<&mut ShapeIc>,
    ) {
        if self.get_object(obj_id).frozen {
            return;
        }
        let shape_id = self.get_object(obj_id).shape_id;
        let is_dict = self.get_object(obj_id).dict.is_some();

        if is_dict {
            let obj = self.get_object_mut(obj_id);
            let dict = obj.dict.as_mut().unwrap();
            let inserted = dict.insert(key, value).is_none();
            if inserted && let Some(order) = &mut obj.dict_order {
                order.push(key);
            }
            return;
        }

        if let Some(slot) = self.shapes.lookup_slot(shape_id, key) {
            let obj = self.get_object_mut(obj_id);
            obj.slots[slot as usize] = value;
            if let Some(cache) = ic {
                cache.shape_id = shape_id;
                cache.slot = slot;
            }
            return;
        }

        if let Some((new_shape, slot)) = self.shapes.transition(shape_id, key) {
            let obj = self.get_object_mut(obj_id);
            obj.shape_id = new_shape;
            obj.slots.push(value);
            self.sync_object_view(obj_id);
            if let Some(cache) = ic {
                cache.shape_id = new_shape;
                cache.slot = slot;
            }
            return;
        }

        self.convert_object_to_dict(obj_id);
        let obj = self.get_object_mut(obj_id);
        obj.dict.as_mut().unwrap().insert(key, value);
        obj.dict_order.as_mut().unwrap().push(key);
    }

    /// Deletes an own property on `obj_id`, converting to dictionary mode if needed.
    pub fn delete_object_prop(&mut self, obj_id: ObjId, key: StrId) -> bool {
        if self.get_object(obj_id).frozen {
            return false;
        }
        if self.get_object(obj_id).dict.is_none() {
            if self
                .shapes
                .lookup_slot(self.get_object(obj_id).shape_id, key)
                .is_none()
            {
                return true;
            }
            self.convert_object_to_dict(obj_id);
        }
        let obj = self.get_object_mut(obj_id);
        if let Some(dict) = &mut obj.dict
            && dict.remove(&key).is_some()
            && let Some(order) = &mut obj.dict_order
        {
            order.retain(|&k| k != key);
        }
        true
    }

    fn convert_object_to_dict(&mut self, obj_id: ObjId) {
        let shape_id = self.get_object(obj_id).shape_id;
        let keys = self.shapes.get(shape_id).keys.clone();
        let obj = self.get_object_mut(obj_id);
        let mut dict = FxHashMap::with_capacity_and_hasher(keys.len() + 4, Default::default());
        for (&k, &v) in keys.iter().zip(obj.slots.iter()) {
            dict.insert(k, v);
        }
        obj.slots.clear();
        obj.dict = Some(dict);
        obj.dict_order = Some(keys);
        self.sync_object_view(obj_id);
    }

    /// Returns own enumerable keys of `obj_id` in insertion order.
    pub fn object_own_keys(&self, obj_id: ObjId) -> Vec<StrId> {
        let obj = self.get_object(obj_id);
        if let Some(order) = &obj.dict_order {
            order.clone()
        } else {
            self.shapes.get(obj.shape_id).keys.clone()
        }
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

    /// Runs a stop-the-world mark-and-sweep collection starting from `roots` and
    /// built-in globals/prototypes. Returns the number of reclaimed heap slots.
    pub fn collect_garbage(&mut self, roots: &[JsValue]) -> usize {
        let mut marked_objs = FxHashSet::default();
        let mut marked_arrs = FxHashSet::default();
        let mut marked_funcs = FxHashSet::default();
        let mut marked_upvals = FxHashSet::default();
        let mut marked_maps = FxHashSet::default();
        let mut marked_sets = FxHashSet::default();
        let mut marked_errs = FxHashSet::default();
        let mut marked_strs = FxHashSet::default();

        let mut worklist: Vec<JsValue> = Vec::with_capacity(roots.len() + self.globals.len() + 16);
        worklist.extend_from_slice(roots);
        worklist.extend(self.globals.values().copied());
        worklist.push(JsValue::from_obj_id(self.global_obj));
        worklist.push(JsValue::from_obj_id(self.protos.object_proto));
        worklist.push(JsValue::from_obj_id(self.protos.array_proto));
        worklist.push(JsValue::from_obj_id(self.protos.string_proto));
        worklist.push(JsValue::from_obj_id(self.protos.number_proto));
        worklist.push(JsValue::from_obj_id(self.protos.function_proto));
        worklist.push(JsValue::from_obj_id(self.protos.map_proto));
        worklist.push(JsValue::from_obj_id(self.protos.set_proto));
        worklist.push(JsValue::from_obj_id(self.protos.error_proto));

        while let Some(val) = worklist.pop() {
            if !val.is_heap_ref() {
                continue;
            }
            if let Some(sid) = val.as_str_id() {
                marked_strs.insert(sid.0);
            } else if let Some(oid) = val.as_obj_id() {
                if !marked_objs.insert(oid.0) {
                    continue;
                }
                if let Some(obj) = &self.objects[oid.index()] {
                    if let Some(proto) = obj.prototype {
                        worklist.push(JsValue::from_obj_id(proto));
                    }
                    if let Some(ctor) = obj.constructor_tag {
                        worklist.push(ctor);
                    }
                    worklist.extend(obj.slots.iter().copied());
                    if let Some(dict) = &obj.dict {
                        for (&k, &v) in dict {
                            marked_strs.insert(k.0);
                            worklist.push(v);
                        }
                    }
                }
            } else if let Some(aid) = val.as_arr_id() {
                if !marked_arrs.insert(aid.0) {
                    continue;
                }
                if let Some(arr) = &self.arrays[aid.index()] {
                    worklist.extend(arr.elements.iter().copied());
                    if let Some(extra) = arr.extra_props {
                        worklist.push(JsValue::from_obj_id(extra));
                    }
                }
            } else if let Some(fid) = val.as_func_id() {
                if !marked_funcs.insert(fid.0) {
                    continue;
                }
                if let Some(cl) = &self.closures[fid.index()] {
                    marked_strs.insert(cl.name.0);
                    if let Some(proto) = cl.prototype {
                        worklist.push(JsValue::from_obj_id(proto));
                    }
                    if let Some(bt) = cl.bound_this {
                        worklist.push(bt);
                    }
                    if let Some(extra) = cl.extra_props {
                        worklist.push(JsValue::from_obj_id(extra));
                    }
                    for &uid in &cl.upvalues {
                        if marked_upvals.insert(uid.0)
                            && let Some(cell) = &self.upvalues[uid.index()]
                        {
                            worklist.push(cell.value);
                        }
                    }
                }
            } else if let Some(mid) = val.as_map_id() {
                if !marked_maps.insert(mid.0) {
                    continue;
                }
                if let Some(map) = &self.maps[mid.index()] {
                    for (k, v) in map.entries.iter().flatten() {
                        worklist.push(*k);
                        worklist.push(*v);
                    }
                }
            } else if let Some(sid) = val.as_set_id() {
                if !marked_sets.insert(sid.0) {
                    continue;
                }
                if let Some(set) = &self.sets[sid.index()] {
                    for v in set.entries.iter().flatten() {
                        worklist.push(*v);
                    }
                }
            } else if let Some(eid) = val.as_err_id() {
                if !marked_errs.insert(eid.0) {
                    continue;
                }
                if let Some(err) = &self.errors[eid.index()] {
                    marked_strs.insert(err.name.0);
                    marked_strs.insert(err.message.0);
                }
            }
        }

        let mut freed = 0usize;

        for (i, slot) in self.objects.iter_mut().enumerate() {
            if slot.is_some() && !marked_objs.contains(&(i as u32)) {
                *slot = None;
                self.fast_objects[i] = FastObjectView::default();
                self.free_objects.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.arrays.iter_mut().enumerate() {
            if slot.is_some() && !marked_arrs.contains(&(i as u32)) {
                *slot = None;
                self.fast_arrays[i] = FastArrayView::default();
                self.free_arrays.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.closures.iter_mut().enumerate() {
            if slot.is_some() && !marked_funcs.contains(&(i as u32)) {
                *slot = None;
                self.free_closures.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.upvalues.iter_mut().enumerate() {
            if slot.is_some() && !marked_upvals.contains(&(i as u32)) {
                *slot = None;
                self.free_upvalues.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.maps.iter_mut().enumerate() {
            if slot.is_some() && !marked_maps.contains(&(i as u32)) {
                *slot = None;
                self.free_maps.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.sets.iter_mut().enumerate() {
            if slot.is_some() && !marked_sets.contains(&(i as u32)) {
                *slot = None;
                self.free_sets.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.errors.iter_mut().enumerate() {
            if slot.is_some() && !marked_errs.contains(&(i as u32)) {
                *slot = None;
                self.free_errors.push(i as u32);
                freed += 1;
            }
        }
        for (i, slot) in self.strings.iter_mut().enumerate() {
            if let Some(s) = slot
                && !s.interned
                && !marked_strs.contains(&(i as u32))
            {
                *slot = None;
                self.free_strings.push(i as u32);
                freed += 1;
            }
        }

        self.alloc_since_gc = 0;
        self.gc_collections += 1;
        freed
    }
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut hash: u64 = bytes.len() as u64;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_ne_bytes(*chunk);
        hash = (hash.rotate_left(5) ^ word).wrapping_mul(K);
    }
    for &b in remainder {
        hash = (hash.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
    }
    hash
}
