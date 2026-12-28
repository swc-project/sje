//! Contiguous slab heap, string interner, closures, collections, and mark-and-sweep GC.

use std::{
    collections::VecDeque,
    fmt,
    mem::MaybeUninit,
    ptr::NonNull,
    rc::{Rc, Weak},
    time::Instant,
};

use num_bigint::BigInt;
use rustc_hash::{FxHashMap, FxHashSet};
use sje_value::{
    ArrId, BigIntId, ErrId, FuncId, JsValue, MapId, NativeFnId, ObjId, SetId, StrId, SymId,
    simd_str,
};
use smallvec::SmallVec;

use crate::{
    error::JsResult,
    exotic::{DynamicImport, ExoticObject, GeneratorResumeKind, Microtask, PromiseStatus},
    global_env::GlobalLexical,
    shape::{ShapeIc, ShapeTable},
};

/// Number of variable-size allocation bytes charged as one extra GC unit.
///
/// With the default `gc_threshold` of 100,000, charging 1 unit per 512 bytes
/// triggers a collection after ~50 MB of variable-size string, array, or
/// buffer allocations while keeping small allocations (< 512 bytes) at their
/// baseline cost of 1.
pub(crate) const GC_BYTES_PER_UNIT: usize = 512;

/// Live heap size, in GC units, below which the collection trigger is not
/// scaled.
///
/// After a collection the trigger becomes `gc_threshold` plus the live units
/// above this size, so with the default threshold a collection starts after
/// as many allocation units as the surviving heap holds. The work to mark the
/// live heap is then proportional to the allocation that triggered the
/// collection, instead of repeating for every `gc_threshold` allocation units.
const GC_PACING_FREE_UNITS: usize = 100_000;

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

    /// Returns whether the code of the closure `fid` is strict mode code, or
    /// `None` when the engine does not record it.
    fn closure_is_strict(&self, _heap: &Heap, _fid: FuncId) -> Option<bool> {
        None
    }

    /// Returns the source text of the function that the closure `fid` runs, or `None` when the
    /// engine does not keep it.
    fn closure_source_text(&self, _heap: &Heap, _fid: FuncId) -> Option<String> {
        None
    }

    fn eval_source(&mut self, _heap: &mut Heap, _source: &str) -> JsResult<JsValue> {
        Err(crate::JsError::error(
            "dynamic evaluation is not available without an active VM",
        ))
    }

    /// Evaluates `source` as the eval code of an indirect eval call (ECMA-262 PerformEval
    /// with `direct = false`).
    fn indirect_eval(&mut self, heap: &mut Heap, source: &str) -> JsResult<JsValue> {
        self.eval_source(heap, source)
    }

    /// Evaluates the original heap string, including any unpaired surrogates.
    fn indirect_eval_string(&mut self, heap: &mut Heap, sid: StrId) -> JsResult<JsValue> {
        let code = heap.get_str(sid).to_owned();
        self.indirect_eval(heap, &code)
    }

    /// Evaluates the module whose namespace object is `ns` synchronously, for an access to a
    /// deferred namespace object of the module (ECMA-262 EvaluateModuleSync).
    fn evaluate_module_sync(&mut self, _heap: &mut Heap, _ns: ObjId) -> JsResult<()> {
        Err(crate::JsError::type_error(
            "deferred module evaluation requires an active VM",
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

    /// Settles the asynchronous evaluation of the module with namespace object `namespace`
    /// after the promise of its body settled with `outcome`.
    fn finish_async_module(
        &mut self,
        _heap: &mut Heap,
        _namespace: ObjId,
        _outcome: Result<JsValue, JsValue>,
    ) -> JsResult<()> {
        Err(crate::JsError::type_error(
            "module evaluation requires an active VM",
        ))
    }

    /// Loads, links, and evaluates the module of a dynamic `import()` and settles its promise.
    fn run_dynamic_import(&mut self, _heap: &mut Heap, _import: DynamicImport) -> JsResult<()> {
        Err(crate::JsError::type_error(
            "dynamic import requires an active VM",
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

/// Internal `[[Call]]` and `[[Construct]]` behavior of a built-in function
/// object, such as `Array` or `Date`, that is an ordinary object with native
/// call slots instead of a native function value.
#[derive(Clone, Copy, Debug)]
pub struct NativeCallSlots {
    /// The native function that `[[Call]]` runs. Its name and arity give the
    /// `name` and `length` own properties of the object.
    pub call: NativeFnId,
    /// The native function that `[[Construct]]` runs. `None` runs `call`.
    pub construct: Option<NativeFnId>,
    /// Whether the object has a `[[Construct]]` internal method.
    pub is_constructor: bool,
}

impl NativeCallSlots {
    /// Returns the slots of a constructor whose `[[Call]]` and `[[Construct]]`
    /// both run `call`.
    pub const fn constructor(call: NativeFnId) -> Self {
        Self {
            call,
            construct: None,
            is_constructor: true,
        }
    }
}

/// Metadata for a registered native host function.
#[derive(Clone, Copy)]
pub struct NativeFnEntry {
    pub name: StrId,
    pub func: NativeFn,
    pub arity: u16,
    /// State of the `name` own property.
    pub name_slot: FnNameSlot,
    /// State of the `length` own property.
    pub length_slot: FnNameSlot,
    pub extra_props: Option<ObjId>,
    /// `[[Prototype]]` of the function when it is not `%Function.prototype%`.
    /// `Some(JsValue::NULL)` is a null prototype.
    pub proto_override: Option<JsValue>,
    /// Whether the function has a `[[Construct]]` internal method. Built-in methods
    /// and other non-constructor functions do not.
    pub is_constructor: bool,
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
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct UpvalueCell {
    pub value: JsValue,
}

const _: () = {
    assert!(core::mem::size_of::<UpvalueCell>() == 8);
    assert!(core::mem::offset_of!(UpvalueCell, value) == 0);
    assert!(core::mem::size_of::<UpvalueId>() == 4);
};

/// Largest number of spare bytes that a concatenation result reserves for later appends.
const MAX_SHARED_SPARE: usize = 64 << 20;

/// Maximum byte length of a non-interned string stored in [`StringArena`].
pub(crate) const STRING_ARENA_MAX_LEN: usize = 256;

/// The largest string, in UTF-8 bytes, that a script can build. Longer results
/// throw a `RangeError`, which keeps every length below the `u32` length field.
pub(crate) const MAX_STRING_BYTES: usize = (1 << 30) - 25;

/// The most bytes that the decimal form of an `i32` takes.
const I32_DECIMAL_MAX_LEN: usize = 11;

/// Size of each bump-allocated byte chunk in [`StringArena`] (64 KiB).
const STRING_ARENA_CHUNK_SIZE: usize = 64 * 1024;

pub(crate) const STR_FLAG_ASCII: u32 = 1 << 31;
const STR_FLAG_INTERNED: u32 = 1 << 30;
const STR_FLAG_ARENA: u32 = 1 << 29;
/// The bytes live in a [`SharedStringBufs`](crate::shared_string::SharedStringBufs) buffer
/// that other strings may share.
const STR_FLAG_SHARED: u32 = 1 << 28;
const STR_CHUNK_MASK: u32 = (1 << 28) - 1;
/// The garbage collector may free the interned string once nothing uses it. Only an
/// interned string with neither [`STR_FLAG_ARENA`] nor [`STR_FLAG_SHARED`] carries this
/// flag, because those two use the low bits for an id.
const STR_FLAG_WEAK_INTERNED: u32 = 1;
/// Tag in the [`Heap::intern_map`] value of a weakly interned string.
const WEAK_INTERN_TAG: u32 = 1 << 31;

/// Heap-allocated JavaScript string with cached ASCII flag.
///
/// Stores a direct non-null UTF-8 byte pointer and byte length so `as_str()`
/// has zero branches. The `NonNull` niche keeps `Option<JsString>` the size of
/// one pointer and two `u32` fields. Short dynamic strings point into
/// [`StringArena`] chunks. Longer and interned strings own an exact-sized
/// `Box<[u8]>`. Long concatenations point into a shared buffer, so appending
/// to the end of such a string does not copy it.
pub struct JsString {
    ptr: NonNull<u8>,
    len: u32,
    meta: u32,
}

const _: () =
    assert!(size_of::<Option<JsString>>() == size_of::<NonNull<u8>>() + 2 * size_of::<u32>());

impl fmt::Debug for JsString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsString")
            .field("data", &self.as_str())
            .field("is_ascii", &self.is_ascii())
            .field("interned", &self.is_interned())
            .finish()
    }
}

impl Drop for JsString {
    #[inline]
    fn drop(&mut self) {
        if !self.is_arena() && !self.is_shared() && self.len > 0 {
            // SAFETY: Non-arena, non-shared `JsString` with `len > 0` owns a `Box<[u8]>` of exact
            // length `self.len` produced via `Box::into_raw`.
            unsafe {
                let slice =
                    core::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len as usize);
                drop(Box::from_raw(slice));
            }
        }
    }
}

impl JsString {
    #[inline]
    pub fn new(data: String, interned: bool) -> Self {
        let is_ascii = simd_str::is_ascii(data.as_bytes());
        Self::from_owned_with_ascii(data, is_ascii, interned)
    }

    #[inline]
    fn empty_with_flags(is_ascii: bool, interned: bool) -> Self {
        let mut meta = 0u32;
        if is_ascii {
            meta |= STR_FLAG_ASCII;
        }
        if interned {
            meta |= STR_FLAG_INTERNED;
        }
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            meta,
        }
    }

    #[inline]
    pub(crate) fn from_owned_with_ascii(data: String, is_ascii: bool, interned: bool) -> Self {
        let len = data.len();
        if len == 0 {
            return Self::empty_with_flags(is_ascii, interned);
        }
        let len_u32 = u32::try_from(len).expect("string length exceeds u32::MAX");
        let boxed: Box<[u8]> = data.into_bytes().into_boxed_slice();
        let raw = Box::into_raw(boxed) as *mut u8;
        let mut meta = 0u32;
        if is_ascii {
            meta |= STR_FLAG_ASCII;
        }
        if interned {
            meta |= STR_FLAG_INTERNED;
        }
        Self {
            // SAFETY: `Box::into_raw` on a non-empty boxed slice is non-null.
            ptr: unsafe { NonNull::new_unchecked(raw) },
            len: len_u32,
            meta,
        }
    }

    #[inline]
    pub(crate) fn from_owned_bytes(bytes: &[u8], is_ascii: bool, interned: bool) -> Self {
        if bytes.is_empty() {
            return Self::empty_with_flags(is_ascii, interned);
        }
        let len_u32 = u32::try_from(bytes.len()).expect("string length exceeds u32::MAX");
        let boxed: Box<[u8]> = bytes.to_vec().into_boxed_slice();
        let raw = Box::into_raw(boxed) as *mut u8;
        let mut meta = 0u32;
        if is_ascii {
            meta |= STR_FLAG_ASCII;
        }
        if interned {
            meta |= STR_FLAG_INTERNED;
        }
        Self {
            // SAFETY: `Box::into_raw` on a non-empty boxed slice is non-null.
            ptr: unsafe { NonNull::new_unchecked(raw) },
            len: len_u32,
            meta,
        }
    }

    #[inline(always)]
    fn from_arena(
        ptr: NonNull<u8>,
        len: usize,
        chunk_id: u32,
        is_ascii: bool,
        interned: bool,
    ) -> Self {
        debug_assert!(len > 0 && len <= STRING_ARENA_MAX_LEN);
        debug_assert!(chunk_id <= STR_CHUNK_MASK);
        let mut meta = STR_FLAG_ARENA | chunk_id;
        if is_ascii {
            meta |= STR_FLAG_ASCII;
        }
        if interned {
            meta |= STR_FLAG_INTERNED;
        }
        Self {
            ptr,
            len: len as u32,
            meta,
        }
    }

    #[inline(always)]
    pub(crate) fn from_shared(ptr: NonNull<u8>, len: usize, buf_id: u32, is_ascii: bool) -> Self {
        debug_assert!(len > 0 && buf_id <= STR_CHUNK_MASK);
        let mut meta = STR_FLAG_SHARED | buf_id;
        if is_ascii {
            meta |= STR_FLAG_ASCII;
        }
        Self {
            ptr,
            len: u32::try_from(len).expect("string length exceeds u32::MAX"),
            meta,
        }
    }

    #[inline(always)]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` readable UTF-8 bytes for the lifetime
        // of `self` (either an owned `Box<[u8]>`, `NonNull::dangling()` for `len == 0`, or
        // a live chunk in `Heap::string_arena`).
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len as usize) }
    }

    #[inline(always)]
    pub fn as_str(&self) -> &str {
        // SAFETY: Every `JsString` constructor only stores valid UTF-8 bytes.
        unsafe { core::str::from_utf8_unchecked(self.as_bytes()) }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn is_ascii(&self) -> bool {
        (self.meta & STR_FLAG_ASCII) != 0
    }

    #[inline(always)]
    pub fn is_interned(&self) -> bool {
        (self.meta & STR_FLAG_INTERNED) != 0
    }

    #[inline(always)]
    pub(crate) fn raw_meta(&self) -> u32 {
        self.meta
    }

    #[inline(always)]
    fn is_arena(&self) -> bool {
        (self.meta & STR_FLAG_ARENA) != 0
    }

    #[inline(always)]
    fn chunk_id(&self) -> u32 {
        debug_assert!(self.is_arena());
        self.meta & STR_CHUNK_MASK
    }

    #[inline(always)]
    pub(crate) fn is_shared(&self) -> bool {
        (self.meta & STR_FLAG_SHARED) != 0
    }

    #[inline(always)]
    pub(crate) fn shared_id(&self) -> u32 {
        debug_assert!(self.is_shared());
        self.meta & STR_CHUNK_MASK
    }

    #[inline(always)]
    fn set_interned(&mut self) {
        self.meta |= STR_FLAG_INTERNED;
    }

    /// Returns whether the string is interned only weakly: the garbage collector frees it
    /// when nothing uses it, unlike a pinned interned string.
    #[inline(always)]
    pub(crate) fn is_weak_interned(&self) -> bool {
        const MASK: u32 =
            STR_FLAG_INTERNED | STR_FLAG_ARENA | STR_FLAG_SHARED | STR_FLAG_WEAK_INTERNED;
        self.meta & MASK == STR_FLAG_INTERNED | STR_FLAG_WEAK_INTERNED
    }

    /// Marks an owned interned string as weakly interned.
    #[inline(always)]
    fn set_weak_interned(&mut self) {
        debug_assert!(self.is_interned() && !self.is_arena() && !self.is_shared());
        self.meta |= STR_FLAG_WEAK_INTERNED;
    }

    /// Makes a weakly interned string pinned.
    #[inline(always)]
    fn clear_weak_interned(&mut self) {
        debug_assert!(self.is_weak_interned());
        self.meta &= !STR_FLAG_WEAK_INTERNED;
    }

    #[inline(always)]
    fn set_chunk_id(&mut self, chunk_id: u32) {
        debug_assert!(self.is_arena());
        debug_assert!(chunk_id <= STR_CHUNK_MASK);
        self.meta = (self.meta & !STR_CHUNK_MASK) | chunk_id;
    }
}

/// Copies `len` bytes from `src` to `dst` inline without calling libc `memcpy`
/// for short slices (`len <= 32`), using overlapping unaligned fixed-width loads/stores.
///
/// # Safety
/// - `src` must be valid for reads of `len` bytes.
/// - `dst` must be valid for writes of `len` bytes.
/// - `src..src+len` and `dst..dst+len` must not overlap.
#[inline(always)]
pub(crate) unsafe fn copy_short_nonoverlapping(src: *const u8, dst: *mut u8, len: usize) {
    unsafe {
        if len <= 16 {
            if len >= 8 {
                let first = src.cast::<u64>().read_unaligned();
                let last = src.add(len - 8).cast::<u64>().read_unaligned();
                dst.cast::<u64>().write_unaligned(first);
                dst.add(len - 8).cast::<u64>().write_unaligned(last);
            } else if len >= 4 {
                let first = src.cast::<u32>().read_unaligned();
                let last = src.add(len - 4).cast::<u32>().read_unaligned();
                dst.cast::<u32>().write_unaligned(first);
                dst.add(len - 4).cast::<u32>().write_unaligned(last);
            } else if len >= 2 {
                let first = src.cast::<u16>().read_unaligned();
                let last = src.add(len - 2).cast::<u16>().read_unaligned();
                dst.cast::<u16>().write_unaligned(first);
                dst.add(len - 2).cast::<u16>().write_unaligned(last);
            } else if len == 1 {
                *dst = *src;
            }
        } else if len <= 32 {
            let v0 = src.cast::<u128>().read_unaligned();
            let v1 = src.add(len - 16).cast::<u128>().read_unaligned();
            dst.cast::<u128>().write_unaligned(v0);
            dst.add(len - 16).cast::<u128>().write_unaligned(v1);
        } else {
            core::ptr::copy_nonoverlapping(src, dst, len);
        }
    }
}

struct StringArenaChunk {
    ptr: NonNull<u8>,
    live_count: u32,
    live_bytes: u32,
}

/// Chunked bump allocator for short dynamic string payloads (`<= STRING_ARENA_MAX_LEN`).
///
/// Each chunk is an independent `Box<[MaybeUninit<u8>]>` of `STRING_ARENA_CHUNK_SIZE`
/// bytes so growing the chunk list never moves existing string bytes. During GC sweep,
/// empty chunks are reset or freed immediately, and sparse chunks (`< 25%` live) are
/// evacuated into fresh space so long-running programs never retain fragmented chunks.
struct StringArena {
    chunks: Vec<Option<StringArenaChunk>>,
    free_chunk_ids: Vec<u32>,
    cached_chunk: Option<NonNull<u8>>,
    cur_chunk_id: u32,
    cur_ptr: *mut u8,
    cur_rem: usize,
    cur_live_count: u32,
    cur_live_bytes: u32,
    has_pending_releases: bool,
}

impl StringArena {
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            free_chunk_ids: Vec::new(),
            cached_chunk: None,
            cur_chunk_id: u32::MAX,
            cur_ptr: core::ptr::null_mut(),
            cur_rem: 0,
            cur_live_count: 0,
            cur_live_bytes: 0,
            has_pending_releases: false,
        }
    }

    #[inline]
    fn drop_raw_chunk(ptr: NonNull<u8>) {
        // SAFETY: Every chunk pointer came from `Box::into_raw(Box::new_uninit_slice(STRING_ARENA_CHUNK_SIZE))`.
        unsafe {
            let slice = core::ptr::slice_from_raw_parts_mut(
                ptr.as_ptr().cast::<MaybeUninit<u8>>(),
                STRING_ARENA_CHUNK_SIZE,
            );
            drop(Box::from_raw(slice));
        }
    }

    #[inline]
    fn recycle_or_drop_chunk(&mut self, ptr: NonNull<u8>) {
        if self.cached_chunk.is_none() {
            self.cached_chunk = Some(ptr);
        } else {
            Self::drop_raw_chunk(ptr);
        }
    }

    #[inline(always)]
    fn alloc_bytes(&mut self, len: usize) -> (NonNull<u8>, u32) {
        debug_assert!(len > 0 && len <= STRING_ARENA_MAX_LEN);
        if len <= self.cur_rem {
            let ptr = self.cur_ptr;
            // SAFETY: `len <= self.cur_rem`, so `ptr..ptr.add(len)` lies within the current chunk.
            unsafe {
                self.cur_ptr = ptr.add(len);
                self.cur_rem -= len;
                self.cur_live_count += 1;
                self.cur_live_bytes += len as u32;
                return (NonNull::new_unchecked(ptr), self.cur_chunk_id);
            }
        }
        self.alloc_bytes_slow(len)
    }

    #[cold]
    #[inline(never)]
    fn alloc_bytes_slow(&mut self, len: usize) -> (NonNull<u8>, u32) {
        self.flush_current();
        let chunk_ptr = if let Some(ptr) = self.cached_chunk.take() {
            ptr
        } else {
            let boxed = Box::<[MaybeUninit<u8>]>::new_uninit_slice(STRING_ARENA_CHUNK_SIZE);
            let raw = Box::into_raw(boxed) as *mut u8;
            // SAFETY: `Box::into_raw` for a non-empty boxed slice is non-null.
            unsafe { NonNull::new_unchecked(raw) }
        };
        let raw = chunk_ptr.as_ptr();
        let chunk = StringArenaChunk {
            ptr: chunk_ptr,
            live_count: 0,
            live_bytes: 0,
        };
        let chunk_id = if let Some(id) = self.free_chunk_ids.pop() {
            self.chunks[id as usize] = Some(chunk);
            id
        } else {
            let id = self.chunks.len();
            assert!(id <= STR_CHUNK_MASK as usize, "string arena exhausted");
            self.chunks.push(Some(chunk));
            id as u32
        };
        self.cur_chunk_id = chunk_id;
        // SAFETY: `len <= STRING_ARENA_MAX_LEN < STRING_ARENA_CHUNK_SIZE`.
        self.cur_ptr = unsafe { raw.add(len) };
        self.cur_rem = STRING_ARENA_CHUNK_SIZE - len;
        self.cur_live_count = 1;
        self.cur_live_bytes = len as u32;
        (chunk_ptr, chunk_id)
    }

    #[inline]
    fn flush_current(&mut self) {
        if self.cur_chunk_id != u32::MAX
            && let Some(chunk) = self.chunks[self.cur_chunk_id as usize].as_mut()
        {
            chunk.live_count = self.cur_live_count;
            chunk.live_bytes = self.cur_live_bytes;
        }
    }

    #[inline]
    fn release_string_live(&mut self, chunk_id: u32, len: usize) {
        self.has_pending_releases = true;
        if chunk_id == self.cur_chunk_id {
            self.cur_live_count -= 1;
            self.cur_live_bytes -= len as u32;
        } else if let Some(chunk) = self.chunks[chunk_id as usize].as_mut() {
            chunk.live_count -= 1;
            chunk.live_bytes -= len as u32;
        }
    }

    #[inline]
    fn release_string_flushed(&mut self, chunk_id: u32, len: usize) {
        self.has_pending_releases = true;
        if let Some(chunk) = self.chunks[chunk_id as usize].as_mut() {
            chunk.live_count -= 1;
            chunk.live_bytes -= len as u32;
        }
    }

    #[cold]
    #[inline(never)]
    fn reclaim_and_compact(&mut self, strings: &mut [Option<JsString>]) {
        self.has_pending_releases = false;
        let mut sparse_count = 0usize;
        let mut sparse_chunks: Vec<bool> = Vec::new();
        let num_chunks = self.chunks.len();

        for cid in 0..num_chunks {
            let Some(chunk) = self.chunks[cid].as_mut() else {
                continue;
            };
            if chunk.live_count == 0 {
                if cid as u32 == self.cur_chunk_id {
                    self.cur_ptr = chunk.ptr.as_ptr();
                    self.cur_rem = STRING_ARENA_CHUNK_SIZE;
                    self.cur_live_count = 0;
                    self.cur_live_bytes = 0;
                } else {
                    let removed = self.chunks[cid].take().expect("checked Some");
                    self.recycle_or_drop_chunk(removed.ptr);
                    self.free_chunk_ids.push(cid as u32);
                }
            } else if cid as u32 == self.cur_chunk_id {
                self.cur_live_count = chunk.live_count;
                self.cur_live_bytes = chunk.live_bytes;
            } else if (chunk.live_bytes as usize) < STRING_ARENA_CHUNK_SIZE / 4 {
                if sparse_chunks.is_empty() {
                    sparse_chunks.resize(num_chunks, false);
                }
                sparse_chunks[cid] = true;
                sparse_count += 1;
            }
        }

        if sparse_count < 2 {
            return;
        }

        for js_str in strings.iter_mut().flatten() {
            if !js_str.is_arena() {
                continue;
            }
            let old_cid = js_str.chunk_id() as usize;
            if old_cid < sparse_chunks.len() && sparse_chunks[old_cid] {
                let len = js_str.len();
                let (new_ptr, new_cid) = self.alloc_bytes(len);
                // SAFETY: `old_cid` is a non-current sparse chunk, so `alloc_bytes`
                // returns disjoint memory in another chunk.
                unsafe {
                    copy_short_nonoverlapping(js_str.ptr.as_ptr(), new_ptr.as_ptr(), len);
                }
                js_str.ptr = new_ptr;
                js_str.set_chunk_id(new_cid);
            }
        }

        for (cid, &is_sparse) in sparse_chunks.iter().enumerate() {
            if is_sparse && let Some(removed) = self.chunks[cid].take() {
                self.recycle_or_drop_chunk(removed.ptr);
                self.free_chunk_ids.push(cid as u32);
            }
        }
    }

    #[cfg(test)]
    fn active_chunk_count(&self) -> usize {
        self.chunks.iter().filter(|c| c.is_some()).count()
    }
}

impl Drop for StringArena {
    fn drop(&mut self) {
        if let Some(ptr) = self.cached_chunk.take() {
            Self::drop_raw_chunk(ptr);
        }
        for slot in &mut self.chunks {
            if let Some(chunk) = slot.take() {
                Self::drop_raw_chunk(chunk.ptr);
            }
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

/// Number of property slots per fixed-address pool block.
const INLINE_SLOT_CAP: usize = 4;
/// `log2` of the number of 4-slot blocks per 32 KiB pool chunk (`1024`).
const SLOT_CHUNK_BLOCKS_SHIFT: u32 = 10;
/// Number of 4-slot blocks per chunk (`1024`).
const SLOT_CHUNK_BLOCKS: usize = 1 << SLOT_CHUNK_BLOCKS_SHIFT;
const SLOT_CHUNK_BLOCKS_MASK: usize = SLOT_CHUNK_BLOCKS - 1;
/// Number of `JsValue` elements per chunk (`4096 * 8 = 32 KiB`).
const SLOT_CHUNK_SLOTS: usize = SLOT_CHUNK_BLOCKS * INLINE_SLOT_CAP;
/// Sentinel block ID for objects whose slots are spilled to `rare.overflow_slots`
/// or cleared in dictionary mode.
const NO_INLINE_BLOCK: u32 = u32::MAX;

/// Fixed-address chunked slab pool of 4-`JsValue` property slot blocks.
///
/// Each 32 KiB chunk is allocated uninitialized on the heap and stored as a raw
/// `*mut JsValue` so growing `chunks` never moves or retags existing allocations.
/// A block's pointer therefore stays permanently valid for [`FastObjectView::slots`]
/// across `Heap::objects` reallocations and pool growth. Readers only access
/// slots below `JsObject::slot_len`, which are always initialized before use.
struct ObjectSlotPool {
    cur_ptr: *mut JsValue,
    next_block: u32,
    /// Upper bound for fast-path bump allocation.
    ///
    /// Equals `(chunks.len() * SLOT_CHUNK_BLOCKS) as u32` when `free_blocks` is
    /// empty, and `0` whenever `free_blocks` is non-empty so [`Self::alloc_block`]
    /// only tests `next_block < bump_end_block` on the hot path.
    bump_end_block: u32,
    free_blocks: Vec<u32>,
    chunks: Vec<*mut JsValue>,
}

impl ObjectSlotPool {
    fn new() -> Self {
        Self {
            cur_ptr: core::ptr::null_mut(),
            next_block: 0,
            bump_end_block: 0,
            free_blocks: Vec::new(),
            chunks: Vec::new(),
        }
    }

    #[inline(always)]
    fn block_ptr(&self, block_id: u32) -> *mut JsValue {
        let chunk_idx = (block_id >> SLOT_CHUNK_BLOCKS_SHIFT) as usize;
        let offset = ((block_id as usize) & SLOT_CHUNK_BLOCKS_MASK) * INLINE_SLOT_CAP;
        // SAFETY: `block_id` was allocated by this pool, so `chunk_idx < self.chunks.len()`
        // and `offset + INLINE_SLOT_CAP <= SLOT_CHUNK_SLOTS`.
        unsafe { self.chunks[chunk_idx].add(offset) }
    }

    #[inline(always)]
    fn alloc_block(&mut self) -> (u32, *mut JsValue) {
        let block_id = self.next_block;
        if block_id < self.bump_end_block {
            let ptr = self.cur_ptr;
            self.next_block = block_id + 1;
            // SAFETY: `block_id < bump_end_block` guarantees `free_blocks` is empty,
            // `chunks` is non-empty, and `cur_ptr` points to a writable `INLINE_SLOT_CAP`
            // block inside the current chunk, so advancing by `INLINE_SLOT_CAP` stays
            // within or at one-past-the-end of the chunk allocation.
            self.cur_ptr = unsafe { ptr.add(INLINE_SLOT_CAP) };
            return (block_id, ptr);
        }
        self.alloc_block_slow()
    }

    #[cold]
    #[inline(never)]
    fn alloc_block_slow(&mut self) -> (u32, *mut JsValue) {
        if let Some(block_id) = self.free_blocks.pop() {
            if self.free_blocks.is_empty() {
                self.bump_end_block = (self.chunks.len() * SLOT_CHUNK_BLOCKS) as u32;
            }
            return (block_id, self.block_ptr(block_id));
        }
        assert!(
            self.chunks.len() < (NO_INLINE_BLOCK as usize / SLOT_CHUNK_BLOCKS),
            "object slot pool exhausted"
        );
        let chunk = Box::<[MaybeUninit<JsValue>]>::new_uninit_slice(SLOT_CHUNK_SLOTS);
        let raw = Box::into_raw(chunk) as *mut JsValue;
        self.chunks.push(raw);
        let block_id = self.next_block;
        self.next_block = block_id + 1;
        self.bump_end_block = (self.chunks.len() * SLOT_CHUNK_BLOCKS) as u32;
        // SAFETY: `SLOT_CHUNK_SLOTS >= INLINE_SLOT_CAP`, so `raw.add(INLINE_SLOT_CAP)`
        // stays within the newly allocated chunk.
        self.cur_ptr = unsafe { raw.add(INLINE_SLOT_CAP) };
        (block_id, raw)
    }

    #[inline]
    fn free_block(&mut self, block_id: u32) {
        debug_assert_ne!(block_id, NO_INLINE_BLOCK);
        self.free_blocks.push(block_id);
        self.bump_end_block = 0;
    }
}

impl Drop for ObjectSlotPool {
    fn drop(&mut self) {
        for &raw in &self.chunks {
            // SAFETY: Every pointer in `self.chunks` was produced by
            // `Box::into_raw(Box::<[MaybeUninit<JsValue>]>::new_uninit_slice(SLOT_CHUNK_SLOTS))`.
            // `JsValue` is `Copy`, so dropping as `Box<[MaybeUninit<JsValue>]>`
            // deallocates the exact layout without reading uninitialized slots.
            unsafe {
                let slice = core::ptr::slice_from_raw_parts_mut(
                    raw.cast::<MaybeUninit<JsValue>>(),
                    SLOT_CHUNK_SLOTS,
                );
                drop(Box::from_raw(slice));
            }
        }
    }
}

/// Lazily allocated side-table for rarely-used object state (dictionary properties,
/// symbol properties, non-default descriptors, private fields, exotic payloads,
/// and spilled property slots beyond the 4-slot inline pool block).
///
/// Packing these behind one `Option<Box<ObjectRareData>>` shrinks [`JsObject`] to 40 bytes
/// so plain object allocations and IC lookups stay compact and cache-friendly.
#[derive(Clone, Debug, Default)]
pub struct ObjectRareData {
    /// Rust state owned by this object. Use persistent handles for any JS values
    /// in the payload, as the collector cannot trace arbitrary Rust types.
    host_data: Option<Rc<dyn std::any::Any>>,
    pub dict: Option<FxHashMap<StrId, JsValue>>,
    pub dict_order: Option<Vec<StrId>>,
    pub symbol_props: Option<FxHashMap<SymId, JsValue>>,
    pub symbol_order: Option<Vec<SymId>>,
    pub attrs: Option<FxHashMap<PropKey, PropAttrs>>,
    pub private_fields: Option<FxHashMap<u64, PrivateSlot>>,
    pub constructor_tag: Option<JsValue>,
    /// Native `[[Call]]` and `[[Construct]]` behavior of a built-in function object.
    pub native_call: Option<NativeCallSlots>,
    pub exotic: Option<ExoticObject>,
    /// Spilled shape-mode property slots once an object exceeds 4 properties
    /// or is pre-sized above 4 properties.
    pub overflow_slots: Option<Vec<JsValue>>,
}

impl ObjectRareData {
    /// Returns the keys of `dict` in insertion order, or `None` when the object keeps no
    /// order list.
    ///
    /// Deleting a key leaves its entry in `dict_order` until a later compaction, and
    /// adding the key again appends a second entry. A key's position is its last entry,
    /// and an entry of a key that `dict` no longer has is stale.
    pub(crate) fn dict_keys_in_order(&self) -> Option<std::borrow::Cow<'_, [StrId]>> {
        let order = self.dict_order.as_deref()?;
        let live = self.dict.as_ref().map_or(0, FxHashMap::len);
        if order.len() == live {
            return Some(std::borrow::Cow::Borrowed(order));
        }
        let dict = self.dict.as_ref()?;
        let mut seen = FxHashSet::default();
        let mut keys: Vec<StrId> = order
            .iter()
            .rev()
            .copied()
            .filter(|k| dict.contains_key(k) && seen.insert(*k))
            .collect();
        keys.reverse();
        Some(std::borrow::Cow::Owned(keys))
    }

    /// Records that `key` was removed from `dict`, in amortized constant time.
    ///
    /// The entry of the key stays in `dict_order` as a stale entry, which
    /// [`ObjectRareData::dict_keys_in_order`] skips. The list is rebuilt once the stale
    /// entries outnumber an eighth of the live keys, so scanning it again stays linear
    /// in the number of deletes.
    fn forget_dict_key(&mut self, key: StrId) {
        let (Some(order), Some(dict)) = (&mut self.dict_order, &self.dict) else {
            return;
        };
        if order.last() == Some(&key) {
            order.pop();
        }
        if order.len() - dict.len().min(order.len()) <= dict.len() / 8 + 8 {
            return;
        }
        let mut seen = FxHashSet::default();
        let mut keys: Vec<StrId> = order
            .iter()
            .rev()
            .copied()
            .filter(|k| dict.contains_key(k) && seen.insert(*k))
            .collect();
        keys.reverse();
        *order = keys;
    }
}

/// Bit flags packing object integrity and rare-data presence into one byte
/// so [`JsObject::is_fast_shape`] compiles to a single `flags == 0` check.
const OBJ_FLAG_NON_EXTENSIBLE: u8 = 1 << 0;
const OBJ_FLAG_SEALED: u8 = 1 << 1;
const OBJ_FLAG_FROZEN: u8 = 1 << 2;
const OBJ_FLAG_HAS_DICT: u8 = 1 << 3;
const OBJ_FLAG_HAS_ATTRS: u8 = 1 << 4;
const OBJ_FLAG_HAS_EXOTIC: u8 = 1 << 5;
/// The collection uses its extra properties object to store a custom prototype.
const OBJ_FLAG_COLLECTION_PROTO: u8 = 1 << 6;
/// Flags that make an object intercept a child's set of any key.
const OBJ_FLAGS_PROTO_SET_INTERCEPT: u8 = OBJ_FLAG_FROZEN | OBJ_FLAG_HAS_EXOTIC;

/// Heap-allocated JavaScript object backed by a hidden-class `Shape`.
///
/// Up to 4 shape-mode property slots live in a fixed-address block owned by
/// `Heap::slot_pool`; objects with 5+ shape properties spill into
/// `rare.overflow_slots`. `slots_ptr` always points to the active backing
/// buffer (or `NonNull::dangling()` when empty/dictionary-mode) and stays
/// synchronized with [`FastObjectView::slots`].
#[derive(Debug)]
pub struct JsObject {
    slots_ptr: *mut JsValue,
    pub rare: Option<Box<ObjectRareData>>,
    /// The `[[Prototype]]` value, including functions and null.
    pub prototype: JsValue,
    pub shape_id: u32,
    inline_block: u32,
    slot_len: u8,
    inline_cap: u8,
    flags: u8,
    pub is_error: bool,
    /// `true` for an arguments object, which has the `Arguments` built-in tag
    /// in `Object.prototype.toString`.
    pub is_arguments: bool,
}

const _: () = {
    assert!(core::mem::size_of::<JsObject>() <= 40);
    assert!(core::mem::size_of::<Option<JsObject>>() <= 40);
};

impl JsObject {
    #[inline(always)]
    fn new_inline(prototype: JsValue, inline_block: u32, slots_ptr: *mut JsValue) -> Self {
        Self::new_inline_with_shape(
            prototype,
            inline_block,
            slots_ptr,
            ShapeTable::EMPTY_SHAPE_ID,
            0,
        )
    }

    #[inline(always)]
    fn new_inline_with_shape(
        prototype: JsValue,
        inline_block: u32,
        slots_ptr: *mut JsValue,
        shape_id: u32,
        slot_len: u8,
    ) -> Self {
        Self {
            slots_ptr,
            rare: None,
            prototype,
            shape_id,
            inline_block,
            slot_len,
            inline_cap: INLINE_SLOT_CAP as u8,
            flags: 0,
            is_error: false,
            is_arguments: false,
        }
    }

    #[cold]
    #[inline(never)]
    fn new_overflow(prototype: Option<ObjId>, cap: usize) -> Self {
        let mut rare = Box::new(ObjectRareData {
            overflow_slots: Some(Vec::with_capacity(cap)),
            ..Default::default()
        });
        let slots_ptr = rare
            .overflow_slots
            .as_mut()
            .expect("initialized overflow_slots")
            .as_mut_ptr();
        Self {
            slots_ptr,
            rare: Some(rare),
            prototype: prototype.map_or(JsValue::NULL, JsValue::from_obj_id),
            shape_id: ShapeTable::EMPTY_SHAPE_ID,
            inline_block: NO_INLINE_BLOCK,
            slot_len: 0,
            inline_cap: 0,
            flags: 0,
            is_error: false,
            is_arguments: false,
        }
    }

    /// Returns the slice of initialized shape-mode property slots.
    #[inline(always)]
    pub fn slots(&self) -> &[JsValue] {
        // SAFETY: `slots_ptr` is always aligned and non-null, and its first
        // `slot_len` elements are initialized `JsValue`s.
        unsafe { core::slice::from_raw_parts(self.slots_ptr, self.slot_len as usize) }
    }

    /// Reads shape-mode property slot `idx`.
    #[inline(always)]
    pub fn get_slot(&self, idx: usize) -> JsValue {
        self.slots()[idx]
    }

    /// Writes shape-mode property slot `idx`.
    #[inline(always)]
    pub fn set_slot(&mut self, idx: usize, value: JsValue) {
        // SAFETY: `slots_ptr` is always aligned and non-null, and its first
        // `slot_len` elements are initialized `JsValue`s owned by this object.
        let slots =
            unsafe { core::slice::from_raw_parts_mut(self.slots_ptr, self.slot_len as usize) };
        slots[idx] = value;
    }

    /// Appends `value` directly into this object's inline 4-slot block if space remains.
    ///
    /// Returns `false` when the object must spill to (or append to) `rare.overflow_slots`.
    #[inline(always)]
    pub fn try_push_inline_slot(&mut self, value: JsValue) -> bool {
        let len = self.slot_len;
        if len < self.inline_cap {
            // SAFETY: `len < inline_cap` implies this object owns a 4-slot block at
            // `slots_ptr` and `len < INLINE_SLOT_CAP`.
            unsafe { self.slots_ptr.add(len as usize).write(value) };
            self.slot_len = len + 1;
            true
        } else {
            false
        }
    }

    /// Returns the raw `*mut u64` slot pointer for [`FastObjectView`].
    #[inline(always)]
    pub fn slots_ptr_u64(&self) -> *mut u64 {
        self.slots_ptr.cast::<u64>()
    }

    /// Returns `true` when this object currently stores slots in the inline 4-slot pool.
    #[inline(always)]
    pub fn is_inline_slots(&self) -> bool {
        self.inline_block != NO_INLINE_BLOCK
    }

    /// Clears shape-mode slot storage prior to dictionary conversion, returning
    /// any owned inline block ID to be freed into `Heap::slot_pool`.
    #[inline]
    fn clear_slots_for_dict(&mut self) -> u32 {
        let block = self.inline_block;
        self.inline_block = NO_INLINE_BLOCK;
        self.inline_cap = 0;
        self.slot_len = 0;
        self.slots_ptr = core::ptr::NonNull::<JsValue>::dangling().as_ptr();
        if let Some(rare) = self.rare.as_deref_mut() {
            rare.overflow_slots = None;
        }
        block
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

    /// Returns `true` when own properties live in shape slots and reads have no exotic
    /// behavior. Unlike [`Self::is_fast_shape`], the object may have non-default
    /// property attributes or integrity flags.
    #[inline(always)]
    pub fn is_slot_backed(&self) -> bool {
        self.flags & (OBJ_FLAG_HAS_DICT | OBJ_FLAG_HAS_EXOTIC) == 0
    }

    /// Returns `true` if this object may intercept a child's set of `key`: it is
    /// frozen or exotic, or it has `key` as an accessor or non-writable data property.
    ///
    /// Every change to property attributes bumps [`Heap::proto_set_version`], so
    /// a cache that relies on this answer stays valid until the next bump.
    #[inline]
    pub fn may_intercept_proto_set_of(&self, key: PropKey) -> bool {
        if self.flags & OBJ_FLAGS_PROTO_SET_INTERCEPT != 0 {
            return true;
        }
        self.attrs()
            .and_then(|m| m.get(&key))
            .is_some_and(|a| a.kind != PropKind::Data { writable: true })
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

/// The largest length that the dense storage of one array can hold.
///
/// Arrays store every index up to their length, so a length near `u32::MAX`
/// would fill many gigabytes. V8 limits its dense element storage similarly.
pub const MAX_DENSE_ARRAY_LENGTH: usize = 1 << 27;

/// Heap-allocated dense JavaScript array.
#[derive(Clone, Debug)]
pub struct JsArray {
    pub elements: Vec<JsValue>,
    pub extra_props: Option<ObjId>,
    pub length_writable: bool,
    pub frozen: bool,
    /// Whether new elements can be added. A non-extensible array always has
    /// non-extensible `extra_props`, which rejects new non-index properties.
    pub extensible: bool,
}

impl JsArray {
    #[inline]
    pub fn new(elements: Vec<JsValue>) -> Self {
        Self {
            elements,
            extra_props: None,
            length_writable: true,
            frozen: false,
            extensible: true,
        }
    }
}

/// Shape and slot of the `push` property of `Array.prototype`.
#[derive(Clone, Copy, Debug)]
struct ArrayPushSlot {
    shape_id: u32,
    slot: u32,
}

/// State of the `length` or `name` own property of a closure or native function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FnNameSlot {
    /// The property is the built-in non-writable value backed by the function's
    /// `arity` or `name` slot.
    Builtin,
    /// The property was redefined and lives in `extra_props`, but keeps its original
    /// position (`length`, then `name`) in the own property key order.
    Redefined,
    /// The property was deleted; a later definition is an ordinary `extra_props`
    /// property.
    Removed,
}

/// Number of entries in [`Heap::proto_slot_cache`]. A power of two.
const PROTO_SLOT_CACHE_LEN: usize = 256;

/// Location of the own data property `key` of the prototype object `proto`, valid
/// while the object keeps `shape_id` and [`Heap::proto_set_version`] equals
/// `version`.
///
/// A value write keeps the property in its slot, so a cache hit reads the current
/// value. A property that is added or deleted changes the shape, and a change of
/// property attributes bumps the version. `version` is `0` in an empty entry, and
/// [`Heap::proto_set_version`] is never `0`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProtoSlotCache {
    version: u64,
    proto: ObjId,
    key: StrId,
    shape_id: u32,
    slot: u32,
}

/// Returns the index in [`Heap::proto_slot_cache`] of the property `key` of `proto`.
#[inline(always)]
fn proto_slot_cache_index(proto: ObjId, key: StrId) -> usize {
    (key.0 ^ proto.0.wrapping_mul(0x9E37_79B9)) as usize & (PROTO_SLOT_CACHE_LEN - 1)
}

/// Heap-allocated JavaScript closure.
#[derive(Clone, Debug)]
pub struct JsClosure {
    pub proto_id: u32,
    pub upvalues: SmallVec<[UpvalueId; 4]>,
    pub name: StrId,
    /// State of the `name` own property.
    pub name_slot: FnNameSlot,
    /// State of the `length` own property.
    pub length_slot: FnNameSlot,
    pub arity: u16,
    /// The `[[Prototype]]` of objects that `new` creates with this closure, or `None`
    /// until the `prototype` object is lazily allocated.
    pub prototype: Option<ObjId>,
    /// Value of the `prototype` own property when it is not an ordinary object, for
    /// example after `F.prototype = 1` or `F.prototype = []`. Then `prototype` holds
    /// `%Object.prototype%`. `new` uses the value as the `[[Prototype]]` of new objects
    /// when it is object-like, and `%Object.prototype%` otherwise (ECMA-262
    /// GetPrototypeFromConstructor). Use [`Heap::closure_instance_prototype`].
    pub prototype_value: Option<JsValue>,
    pub prototype_writable: bool,
    pub bound_this: Option<JsValue>,
    pub is_arrow: bool,
    /// `true` when the closure has a `[[Construct]]` method: it is not an
    /// arrow, generator, async function, or method.
    pub is_constructor: bool,
    /// `true` when the closure is the constructor of a class. Calling it without `new`
    /// throws a `TypeError` (ECMA-262 [[Call]] of a class constructor).
    pub is_class_constructor: bool,
    /// `true` when the closure has an own `prototype` property: it is a constructor or a
    /// generator function (ECMA-262 MakeConstructor and the generator `prototype`).
    pub has_prototype: bool,
    /// The kind of generator function, which selects the `[[Prototype]]` of the lazily
    /// created `prototype` object and the default prototype of generator objects.
    pub generator: GeneratorKind,
    pub extra_props: Option<ObjId>,
    pub home_object: Option<JsValue>,
    /// `[[Prototype]]` of the closure when it is not `%Function.prototype%`.
    /// `Some(JsValue::NULL)` is a null prototype. For a derived class constructor,
    /// this is the superclass constructor that `super()` calls.
    pub proto_override: Option<JsValue>,
    /// Whether the closure is a derived class constructor (`[[ConstructorKind]]`
    /// is `derived`).
    pub is_derived: bool,
    pub field_init: Option<JsValue>,
    pub module_exports: Option<ObjId>,
}

/// Whether a closure is a generator function, and of which kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GeneratorKind {
    /// Not a generator function.
    #[default]
    None,
    /// A `function*` or generator method.
    Sync,
    /// An `async function*` or async generator method.
    Async,
}

impl JsClosure {
    /// Returns `(is_constructor, has_prototype, generator)` for a closure of a function
    /// with the given kind flags.
    pub fn kind_fields(
        is_arrow: bool,
        is_generator: bool,
        is_async: bool,
        is_method: bool,
    ) -> (bool, bool, GeneratorKind) {
        let generator = match (is_generator, is_async) {
            (false, _) => GeneratorKind::None,
            (true, false) => GeneratorKind::Sync,
            (true, true) => GeneratorKind::Async,
        };
        let is_constructor = !is_arrow && !is_generator && !is_async && !is_method;
        (is_constructor, is_constructor || is_generator, generator)
    }
}

/// Hashable key implementing ECMAScript `SameValueZero` for `Map` and `Set`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CollectionKey {
    Raw(u64),
    Str(String),
    Unpaired(Rc<[u16]>),
    BigInt(BigInt),
}

/// Logical insertion indices survive deletion, compaction, and clear.
/// Only the prefix retained by the last compaction needs explicit indices.
/// New slots follow the prefix in consecutive order.
#[derive(Clone, Debug, Default)]
pub(crate) struct CollectionOrder {
    prefix: Vec<usize>,
    tail_start: usize,
}

impl CollectionOrder {
    pub(crate) fn position(&self, cursor: usize) -> usize {
        if cursor >= self.tail_start {
            self.prefix.len() + (cursor - self.tail_start)
        } else {
            self.prefix.partition_point(|&id| id < cursor)
        }
    }

    pub(crate) fn cursor(&self, pos: usize) -> usize {
        if pos < self.prefix.len() {
            self.prefix[pos]
        } else {
            self.tail_start + (pos - self.prefix.len())
        }
    }

    pub(crate) fn clear(&mut self, slots: usize) {
        self.tail_start = self.cursor(slots);
        self.prefix.clear();
    }

    pub(crate) fn compact<T>(
        &mut self,
        entries: &mut Vec<Option<T>>,
        index: &mut FxHashMap<CollectionKey, usize>,
    ) {
        if index.is_empty() {
            self.clear(entries.len());
            entries.clear();
            return;
        }
        if entries.len() < 32 || index.len() > entries.len() / 2 {
            return;
        }
        let tail_start = self.cursor(entries.len());
        let mut prefix = Vec::with_capacity(index.len());
        let mut remap = vec![0; entries.len()];
        for (pos, entry) in entries.iter().enumerate() {
            if entry.is_some() {
                remap[pos] = prefix.len();
                prefix.push(self.cursor(pos));
            }
        }
        entries.retain(Option::is_some);
        for slot in index.values_mut() {
            *slot = remap[*slot];
        }
        self.prefix = prefix;
        self.tail_start = tail_start;
    }
}

/// Heap-allocated insertion-ordered JavaScript `Map`.
#[derive(Clone, Debug, Default)]
pub struct JsMap {
    pub entries: Vec<Option<(JsValue, JsValue)>>,
    pub index: FxHashMap<CollectionKey, usize>,
    pub len: usize,
    pub(crate) order: CollectionOrder,
    pub extra_props: Option<ObjId>,
}

/// Heap-allocated insertion-ordered JavaScript `Set`.
#[derive(Clone, Debug, Default)]
pub struct JsSet {
    pub entries: Vec<Option<JsValue>>,
    pub index: FxHashMap<CollectionKey, usize>,
    pub len: usize,
    pub(crate) order: CollectionOrder,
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

/// Names of the NativeError constructors (ECMA-262 20.5.5), plus `AggregateError` and
/// `SuppressedError`, in the order of [`BuiltinPrototypes::native_error_protos`].
pub const NATIVE_ERROR_NAMES: [&str; 8] = [
    "EvalError",
    "RangeError",
    "ReferenceError",
    "SyntaxError",
    "TypeError",
    "URIError",
    "AggregateError",
    "SuppressedError",
];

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
    pub async_function_proto: ObjId,
    pub generator_function_proto: ObjId,
    pub async_generator_function_proto: ObjId,
    pub map_proto: ObjId,
    pub set_proto: ObjId,
    pub error_proto: ObjId,
    pub iterator_proto: ObjId,
    /// Prototypes of the built-in iterator kinds, each inheriting from `iterator_proto`.
    pub iterator_kind_protos: IteratorKindProtos,
    pub async_iterator_proto: ObjId,
    pub generator_proto: ObjId,
    pub async_generator_proto: ObjId,
    pub async_from_sync_iterator_proto: ObjId,
    pub promise_proto: ObjId,
    pub regexp_proto: ObjId,
    pub weak_map_proto: ObjId,
    pub weak_set_proto: ObjId,
    pub weak_ref_proto: ObjId,
    pub finalization_registry_proto: ObjId,
    pub disposable_stack_proto: ObjId,
    pub async_disposable_stack_proto: ObjId,
    pub array_buffer_proto: ObjId,
    pub shared_array_buffer_proto: ObjId,
    pub data_view_proto: ObjId,
    pub typed_array_base_proto: ObjId,
    pub typed_array_protos: [ObjId; 12],
    pub date_proto: ObjId,
    /// Prototypes of the Temporal types, indexed by `temporal::Kind`.
    pub temporal_protos: [ObjId; crate::temporal::KIND_COUNT],
    /// Prototypes of the errors named in [`NATIVE_ERROR_NAMES`], in the same order.
    pub native_error_protos: [ObjId; 8],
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

/// Prototypes of the built-in iterator kinds (`%ArrayIteratorPrototype%` and so on).
#[derive(Clone, Copy, Debug)]
pub struct IteratorKindProtos {
    pub array: ObjId,
    pub string: ObjId,
    pub map: ObjId,
    pub set: ObjId,
    pub regexp_string: ObjId,
    /// `%IteratorHelperPrototype%`.
    pub helper: ObjId,
    /// `%WrapForValidIteratorPrototype%`.
    pub wrap: ObjId,
}

impl IteratorKindProtos {
    /// Returns all prototypes, for GC rooting.
    pub fn all(&self) -> [ObjId; 7] {
        [
            self.array,
            self.string,
            self.map,
            self.set,
            self.regexp_string,
            self.helper,
            self.wrap,
        ]
    }
}

/// Original `next` methods of the built-in iterator prototypes, in the order of
/// [`IteratorKindProtos`].
#[derive(Clone, Copy, Debug, Default)]
pub struct IteratorKindNextFns {
    pub array: Option<NativeFnId>,
    pub string: Option<NativeFnId>,
    pub map: Option<NativeFnId>,
    pub set: Option<NativeFnId>,
    pub regexp_string: Option<NativeFnId>,
    pub helper: Option<NativeFnId>,
    pub wrap: Option<NativeFnId>,
}

/// Original built-in iterator method IDs used to guard fast-path iteration.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinIterFns {
    pub arr_values: Option<NativeFnId>,
    pub str_iter: Option<NativeFnId>,
    pub map_entries: Option<NativeFnId>,
    pub set_values: Option<NativeFnId>,
    pub next_fns: IteratorKindNextFns,
    pub next_key: Option<StrId>,
}

/// A host root that can outlive its heap without keeping the heap alive.
#[derive(Clone)]
pub struct Persistent {
    owner: Weak<()>,
    value: Rc<JsValue>,
}

impl Persistent {
    /// Returns the value only when the supplied heap owns this root.
    pub fn get(&self, heap: &Heap) -> Option<JsValue> {
        let owner = heap.host_owner.as_ref()?;
        Weak::ptr_eq(&self.owner, &Rc::downgrade(owner)).then_some(*self.value)
    }
}

/// Contiguous slab heap managing all SJE runtime objects, shapes, globals, and GC.
pub struct Heap {
    pub(crate) execution: Option<Box<crate::limits::ExecutionState>>,
    pub shapes: ShapeTable,
    // `strings` MUST be declared before `string_arena` so `JsString` entries drop
    // before the arena chunks they may reference. Kept crate-private so callers
    // cannot move an arena-backed `JsString` out of its owning `Heap`.
    pub(crate) strings: Vec<Option<JsString>>,
    string_arena: StringArena,
    shared_strings: crate::shared_string::SharedStringBufs,
    /// Position tables for the UTF-16 indices of long non-ASCII strings.
    pub(crate) utf16_index: crate::utf16_index::Utf16IndexCache,
    /// Maps interned text to its string. The `StrId` of a weakly interned string carries
    /// [`WEAK_INTERN_TAG`].
    intern_map: FxHashMap<String, StrId>,
    /// Number of weakly interned strings.
    weak_interned: usize,
    /// Whether a collection may free weakly interned strings and the shapes that use them.
    /// Native code that runs JavaScript can hold such a key in a Rust local, so the VM
    /// turns this off while it runs nested.
    weak_intern_sweep: bool,
    free_strings: Vec<u32>,
    /// Exact code units for strings with unpaired surrogates. Their UTF-8
    /// view has one replacement character per unpaired unit.
    unpaired_strings: FxHashMap<StrId, Rc<[u16]>>,
    interned_unpaired: FxHashMap<Rc<[u16]>, StrId>,
    /// Cached UTF-16 code units and `u`/`v`-mode table for one non-ASCII string.
    pub(crate) regexp_input_cache: crate::regexp::RegExpInputCache,
    /// The original `RegExp` built-ins that the RegExp fast paths check for.
    pub(crate) regexp_pristine: crate::regexp::RegExpPristine,

    objects: Vec<Option<JsObject>>,
    pub fast_objects: Vec<FastObjectView>,
    free_objects: Vec<u32>,
    slot_pool: ObjectSlotPool,

    pub arrays: Vec<Option<JsArray>>,
    pub fast_arrays: Vec<FastArrayView>,
    free_arrays: Vec<u32>,

    pub closures: Vec<Option<JsClosure>>,
    free_closures: Vec<u32>,

    pub upvalues: Vec<UpvalueCell>,
    upvalue_live: Vec<bool>,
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
    /// The abstract `Iterator` constructor, which only subclasses can construct.
    pub iterator_ctor: Option<ObjId>,
    /// The intrinsic `%Function.prototype%[@@hasInstance]`, which `instanceof`
    /// evaluates without a native call.
    pub function_has_instance: Option<NativeFnId>,
    /// The intrinsic `%Promise%` constructor.
    pub promise_ctor: Option<ObjId>,
    /// Native getter installed as the intrinsic `%Promise%[@@species]` accessor.
    pub promise_species_getter: Option<NativeFnId>,
    /// The intrinsic `%Promise.prototype.then%` function.
    pub promise_then_fn: Option<NativeFnId>,
    pub object_ctor: Option<ObjId>,
    pub array_buffer_ctor: Option<ObjId>,
    pub shared_array_buffer_ctor: Option<ObjId>,
    pub data_view_ctor: Option<ObjId>,
    /// The 12 concrete TypedArray constructors, indexed by `TypedArrayKind`.
    pub typed_array_ctors: [Option<ObjId>; 12],
    /// Intrinsic `%Array%` constructor used by `ArraySpeciesCreate`.
    pub array_ctor: Option<ObjId>,
    /// Native getter installed as the intrinsic `%Array%[@@species]` accessor.
    pub array_species_getter: Option<NativeFnId>,
    /// Native function of the intrinsic `%eval%`, which a direct eval call must target.
    pub eval_fn: Option<NativeFnId>,
    /// The global object, which backs the object record of the global environment.
    pub global_obj: ObjId,
    /// The declarative record of the global environment: the `let`, `const`, and `class`
    /// declarations of scripts.
    pub global_lexicals: FxHashMap<StrId, GlobalLexical>,
    /// Monotonic version counter bumped on every change to the global environment: to
    /// `global_lexicals` and to any state of the global object. A cached value of a global
    /// binding stays valid while the counter does not change.
    pub globals_version: u64,
    /// Monotonic version counter bumped whenever any object gains a prototype-set
    /// intercepting flag/descriptor/exotic state, changes its `[[Prototype]]`, or
    /// GC runs (preventing recycled `ObjId` false hits).
    pub proto_set_version: u64,
    /// Prototypes without enumerable string keys that `for-in` statements found
    /// recently, each with its shape ID and the [`Heap::proto_set_version`] at that
    /// time. A changed shape, version, or dictionary mode makes an entry stale.
    pub(crate) for_in_empty_protos: [(ObjId, u32, u64); 4],
    pub(crate) for_in_empty_protos_next: usize,
    /// Shapes without array index keys that `for-in` statements found recently. A
    /// shape never changes, so an entry stays valid.
    pub(crate) for_in_no_index_shapes: [u32; 4],
    pub(crate) for_in_no_index_shapes_next: usize,
    /// The first `state` of the `for-in` loop whose keys [`Heap::for_in_keys`] collected
    /// last. The `ForInHas` instruction reads it at the first key of the loop.
    pub for_in_initial_state: JsValue,
    /// The `%ThrowTypeError%` function: the accessor of `Function.prototype.caller`,
    /// `Function.prototype.arguments`, and `callee` of unmapped arguments objects.
    pub(crate) throw_type_error: Option<NativeFnId>,

    /// Built-in method dispatch tables for fast primitive/collection method lookup.
    pub array_methods: FxHashMap<StrId, NativeFnId>,
    /// Location of the intrinsic `Array.prototype.push` in the shape-mode slots of
    /// `Array.prototype`, which the one-argument push fast paths check.
    array_push_slot: Option<ArrayPushSlot>,
    /// The native function of the intrinsic `Array.prototype.push`.
    pub array_push_fn: Option<NativeFnId>,
    pub string_methods: FxHashMap<StrId, NativeFnId>,
    pub number_methods: FxHashMap<StrId, NativeFnId>,
    pub boolean_methods: FxHashMap<StrId, NativeFnId>,
    pub bigint_methods: FxHashMap<StrId, NativeFnId>,
    pub symbol_methods: FxHashMap<StrId, NativeFnId>,
    pub map_methods: FxHashMap<StrId, NativeFnId>,
    pub set_methods: FxHashMap<StrId, NativeFnId>,
    pub function_methods: FxHashMap<StrId, NativeFnId>,
    /// The `[[Construct]]` functions of `Map`, `Set`, `WeakMap` and `WeakSet`, in the
    /// order of [`crate::builtins::CollectionKind`].
    pub(crate) collection_construct_fns: [Option<NativeFnId>; 4],
    /// Direct-mapped slot caches of own data properties of the built-in prototypes
    /// that a property read on a primitive or a function starts at, indexed by
    /// [`proto_slot_cache_index`].
    pub(crate) proto_slot_cache: Box<[ProtoSlotCache; PROTO_SLOT_CACHE_LEN]>,
    pub builtin_iter_fns: BuiltinIterFns,

    /// Next unique runtime brand ID for private class fields.
    pub next_private_brand: u32,
    /// Whether the heap holds a deferred module namespace object. Property lookups skip
    /// the search for one on prototype chains while it is false.
    pub(crate) has_deferred_namespaces: bool,
    /// A host can opt in to rejection reporting at its end-of-turn checkpoint.
    pub(crate) unhandled_rejections: Option<FxHashSet<ObjId>>,
    /// FIFO microtask queue for Promises, `async`/`await`, and `queueMicrotask`.
    pub microtasks: VecDeque<Microtask>,
    /// Dynamic imports that the host starts when the microtask queue is empty.
    pub(crate) dynamic_imports: VecDeque<DynamicImport>,
    /// Pending `Atomics.waitAsync` waiters awaiting `Atomics.notify` or timeout.
    pub atomic_waiters: Vec<crate::binary::AtomicWaiter>,

    /// Optional captured stdout lines for testing.
    pub captured_output: Option<Vec<String>>,
    pub(crate) console_groups: usize,
    pub(crate) console_counts: FxHashMap<String, u64>,
    /// Active `console.time` timers.
    pub timers: FxHashMap<String, Instant>,
    /// Runtime start instant for `performance.now()`.
    pub start_time: Instant,

    /// Simple deterministic PRNG state for `Math.random()`.
    pub rng_state: u64,

    /// Allocation counters for GC scheduling.
    pub alloc_since_gc: usize,
    /// Allocation units that start a collection. Each collection raises it with
    /// the live heap size; see [`Heap::set_gc_threshold`] for the base value.
    pub gc_threshold: usize,
    /// Base allocation units between collections, before scaling by live size.
    gc_threshold_base: usize,
    /// Container growth bytes not yet charged as a whole GC unit.
    gc_growth_bytes: usize,
    pub gc_collections: usize,
    /// Temporary runtime GC roots held across reentrant JS invocations.
    pub(crate) temp_roots: Vec<JsValue>,
    host_owner: Option<Rc<()>>,
    host_roots: Vec<Weak<JsValue>>,
    /// Receivers currently being converted by `Array.prototype.join` or
    /// `Array.prototype.toLocaleString` (cycle guard).
    pub(crate) active_array_joins: Vec<JsValue>,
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

        let mut slot_pool = ObjectSlotPool::new();
        let mut objects = Vec::with_capacity(256);
        let mut fast_objects = Vec::with_capacity(256);
        let mut alloc_proto = |proto: Option<ObjId>| -> ObjId {
            let id = ObjId(objects.len() as u32);
            let (block_id, slots_ptr) = slot_pool.alloc_block();
            let obj = JsObject::new_inline(
                proto.map_or(JsValue::NULL, JsValue::from_obj_id),
                block_id,
                slots_ptr,
            );
            fast_objects.push(FastObjectView {
                slots: slots_ptr.cast::<u64>(),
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
        let boolean_proto = alloc_proto(Some(object_proto));
        let bigint_proto = alloc_proto(Some(object_proto));
        let symbol_proto = alloc_proto(Some(object_proto));
        let function_proto = alloc_proto(Some(object_proto));
        let async_function_proto = alloc_proto(Some(function_proto));
        let generator_function_proto = alloc_proto(Some(function_proto));
        let async_generator_function_proto = alloc_proto(Some(function_proto));
        let map_proto = alloc_proto(Some(object_proto));
        let set_proto = alloc_proto(Some(object_proto));
        let error_proto = alloc_proto(Some(object_proto));
        let native_error_protos =
            [(); NATIVE_ERROR_NAMES.len()].map(|()| alloc_proto(Some(error_proto)));
        let iterator_proto = alloc_proto(Some(object_proto));
        let iterator_kind_protos = IteratorKindProtos {
            array: alloc_proto(Some(iterator_proto)),
            string: alloc_proto(Some(iterator_proto)),
            map: alloc_proto(Some(iterator_proto)),
            set: alloc_proto(Some(iterator_proto)),
            regexp_string: alloc_proto(Some(iterator_proto)),
            helper: alloc_proto(Some(iterator_proto)),
            wrap: alloc_proto(Some(iterator_proto)),
        };
        let async_iterator_proto = alloc_proto(Some(object_proto));
        let generator_proto = alloc_proto(Some(iterator_proto));
        let async_generator_proto = alloc_proto(Some(async_iterator_proto));
        let async_from_sync_iterator_proto = alloc_proto(Some(async_iterator_proto));
        let promise_proto = alloc_proto(Some(object_proto));
        let regexp_proto = alloc_proto(Some(object_proto));
        let weak_map_proto = alloc_proto(Some(object_proto));
        let weak_set_proto = alloc_proto(Some(object_proto));
        let weak_ref_proto = alloc_proto(Some(object_proto));
        let finalization_registry_proto = alloc_proto(Some(object_proto));
        let disposable_stack_proto = alloc_proto(Some(object_proto));
        let async_disposable_stack_proto = alloc_proto(Some(object_proto));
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
        let temporal_protos: [ObjId; crate::temporal::KIND_COUNT] =
            std::array::from_fn(|_| alloc_proto(Some(object_proto)));
        let global_obj = alloc_proto(Some(object_proto));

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
            execution: None,
            shapes: ShapeTable::new(),
            strings,
            string_arena: StringArena::new(),
            shared_strings: crate::shared_string::SharedStringBufs::default(),
            utf16_index: crate::utf16_index::Utf16IndexCache::default(),
            intern_map,
            weak_interned: 0,
            weak_intern_sweep: true,
            free_strings: Vec::new(),
            unpaired_strings: FxHashMap::default(),
            interned_unpaired: FxHashMap::default(),
            regexp_input_cache: crate::regexp::RegExpInputCache::default(),
            regexp_pristine: crate::regexp::RegExpPristine::default(),
            objects,
            fast_objects,
            free_objects: Vec::new(),
            slot_pool,
            arrays: Vec::with_capacity(128),
            fast_arrays: Vec::with_capacity(128),
            free_arrays: Vec::new(),
            closures: Vec::with_capacity(128),
            free_closures: Vec::new(),
            upvalues: Vec::with_capacity(64),
            upvalue_live: Vec::with_capacity(64),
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
                async_function_proto,
                generator_function_proto,
                async_generator_function_proto,
                map_proto,
                set_proto,
                error_proto,
                iterator_proto,
                iterator_kind_protos,
                async_iterator_proto,
                generator_proto,
                async_generator_proto,
                async_from_sync_iterator_proto,
                promise_proto,
                regexp_proto,
                weak_map_proto,
                weak_set_proto,
                weak_ref_proto,
                finalization_registry_proto,
                disposable_stack_proto,
                async_disposable_stack_proto,
                array_buffer_proto,
                shared_array_buffer_proto,
                data_view_proto,
                typed_array_base_proto,
                typed_array_protos,
                date_proto,
                temporal_protos,
                native_error_protos,
            },
            object_ctor: None,
            iterator_ctor: None,
            function_has_instance: None,
            promise_ctor: None,
            promise_species_getter: None,
            promise_then_fn: None,
            array_buffer_ctor: None,
            shared_array_buffer_ctor: None,
            data_view_ctor: None,
            typed_array_ctors: [None; 12],
            array_ctor: None,
            array_species_getter: None,
            eval_fn: None,
            global_obj,
            global_lexicals: FxHashMap::default(),
            globals_version: 1,
            proto_set_version: 1,
            for_in_empty_protos: [(ObjId(0), 0, 0); 4],
            for_in_empty_protos_next: 0,
            // The empty root shape has no keys, so it is a valid initial entry.
            for_in_no_index_shapes: [ShapeTable::EMPTY_SHAPE_ID; 4],
            for_in_no_index_shapes_next: 0,
            for_in_initial_state: JsValue::TRUE,
            throw_type_error: None,
            array_methods: FxHashMap::default(),
            array_push_slot: None,
            array_push_fn: None,
            string_methods: FxHashMap::default(),
            number_methods: FxHashMap::default(),
            boolean_methods: FxHashMap::default(),
            bigint_methods: FxHashMap::default(),
            symbol_methods: FxHashMap::default(),
            map_methods: FxHashMap::default(),
            set_methods: FxHashMap::default(),
            function_methods: FxHashMap::default(),
            collection_construct_fns: [None; 4],
            proto_slot_cache: Box::new([ProtoSlotCache::default(); PROTO_SLOT_CACHE_LEN]),
            builtin_iter_fns: BuiltinIterFns::default(),
            next_private_brand: 1,
            has_deferred_namespaces: false,
            unhandled_rejections: None,
            microtasks: VecDeque::new(),
            dynamic_imports: VecDeque::new(),
            atomic_waiters: Vec::new(),
            captured_output: None,
            console_groups: 0,
            console_counts: FxHashMap::default(),
            timers: FxHashMap::default(),
            start_time: Instant::now(),
            rng_state: std::hash::BuildHasher::hash_one(
                &std::collections::hash_map::RandomState::new(),
                (),
            ),
            alloc_since_gc: 0,
            gc_threshold: 100_000,
            gc_threshold_base: 100_000,
            gc_growth_bytes: 0,
            gc_collections: 0,
            temp_roots: Vec::new(),
            host_owner: None,
            host_roots: Vec::new(),
            active_array_joins: Vec::new(),
            error_to_string_depth: 0,
            native_roots: core::ptr::null(),
        }
    }

    /// Keeps a value alive until the host drops the last copy of its handle.
    pub fn persist(&mut self, value: JsValue) -> Persistent {
        let owner = Rc::downgrade(self.host_owner.get_or_insert_with(Default::default));
        let value = Rc::new(value);
        if value.is_heap_ref() {
            // Hosts can make and drop handles without allocating in the JS heap.
            // Prune dead entries even when no collection occurs between calls.
            if self.host_roots.len() == self.host_roots.capacity() {
                self.host_roots.retain(|root| root.strong_count() != 0);
                self.host_roots.reserve(self.host_roots.len() / 2);
            }
            self.host_roots.push(Rc::downgrade(&value));
        }
        Persistent { owner, value }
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

    /// Interns a string slice, returning a pinned `StrId` valid for the lifetime of the heap.
    ///
    /// Use [`Self::intern_weak`] for text that a script computes.
    #[inline]
    pub fn intern(&mut self, s: &str) -> StrId {
        if let Some(&id) = self.intern_map.get(s) {
            if id.0 & WEAK_INTERN_TAG != 0 {
                return self.pin_weak_interned(s);
            }
            return id;
        }
        let id = self.alloc_string_raw(JsString::new(s.to_owned(), true));
        self.intern_map.insert(s.to_owned(), id);
        id
    }

    /// Makes the weakly interned string `s` pinned.
    #[cold]
    fn pin_weak_interned(&mut self, s: &str) -> StrId {
        let tagged = self.intern_map.get_mut(s).expect("weakly interned text");
        let id = StrId(tagged.0 & !WEAK_INTERN_TAG);
        *tagged = id;
        self.strings[id.index()]
            .as_mut()
            .expect("valid StrId")
            .clear_weak_interned();
        self.weak_interned -= 1;
        self.shapes.clear_weak_key(id);
        id
    }

    /// Interns the text of a property key that a script computes, such as a JSON key.
    ///
    /// The string stays valid while a live string value, object property or shape uses it.
    /// Once nothing does, a garbage collection frees it, and so it frees the shapes that
    /// have it as a key. Native code must not keep the result in a Rust local across a call
    /// that can run JavaScript.
    #[inline]
    pub fn intern_weak(&mut self, s: &str) -> StrId {
        if let Some(&id) = self.intern_map.get(s) {
            return StrId(id.0 & !WEAK_INTERN_TAG);
        }
        let mut js_str = JsString::new(s.to_owned(), true);
        js_str.set_weak_interned();
        let id = self.alloc_string_raw(js_str);
        self.register_weak_interned(s.to_owned(), id);
        id
    }

    fn register_weak_interned(&mut self, text: String, id: StrId) {
        assert!(id.0 & WEAK_INTERN_TAG == 0, "string ids exhausted");
        self.intern_map.insert(text, StrId(id.0 | WEAK_INTERN_TAG));
        self.weak_interned += 1;
        self.shapes.set_weak_key(id);
    }

    /// Ensures an existing `StrId` is interned, returning the canonical `StrId`. A string
    /// that this call interns is weakly interned; see [`Self::intern_weak`].
    #[inline]
    pub fn intern_str_id(&mut self, sid: StrId) -> StrId {
        let s = self.get_string(sid);
        if s.is_interned() {
            return sid;
        }
        if !s.is_ascii()
            && let Some(units) = self.unpaired_strings.get(&sid)
        {
            // alloc_unpaired_string always uses owned storage.
            debug_assert!(!s.is_arena());
            let id = *self.interned_unpaired.entry(units.clone()).or_insert(sid);
            if id == sid {
                self.strings[sid.index()]
                    .as_mut()
                    .expect("valid StrId")
                    .set_interned();
            }
            return id;
        }
        if let Some(&id) = self.intern_map.get(s.as_str()) {
            return StrId(id.0 & !WEAK_INTERN_TAG);
        }
        let key = s.as_str().to_owned();
        let is_ascii = s.is_ascii();
        if s.is_arena() {
            let chunk_id = s.chunk_id();
            let len = s.len();
            let owned = JsString::from_owned_with_ascii(key.clone(), is_ascii, true);
            self.strings[sid.index()] = Some(owned);
            self.string_arena.release_string_live(chunk_id, len);
        } else if s.is_shared() {
            // An interned string must not pin a shared buffer.
            let buf_id = s.shared_id();
            let owned = JsString::from_owned_with_ascii(key.clone(), is_ascii, true);
            self.strings[sid.index()] = Some(owned);
            self.shared_strings.release(buf_id);
        } else {
            self.strings[sid.index()]
                .as_mut()
                .expect("valid StrId")
                .set_interned();
        }
        self.strings[sid.index()]
            .as_mut()
            .expect("valid StrId")
            .set_weak_interned();
        self.register_weak_interned(key, sid);
        sid
    }

    /// Sets whether a garbage collection may free weakly interned strings and the shapes
    /// that use them. The VM clears it while native code that holds keys in Rust locals
    /// can run.
    pub fn set_weak_intern_sweep(&mut self, allowed: bool) {
        self.weak_intern_sweep = allowed;
    }

    /// Returns the exact UTF-16 units when a string has unpaired surrogates.
    pub fn unpaired_units(&self, sid: StrId) -> Option<&[u16]> {
        self.unpaired_strings.get(&sid).map(Rc::as_ref)
    }

    pub(crate) fn string_units(&self, sid: StrId) -> Vec<u16> {
        match self.unpaired_units(sid) {
            Some(units) => units.to_vec(),
            None => self.get_str(sid).encode_utf16().collect(),
        }
    }

    /// Allocates a string from exact JavaScript UTF-16 code units.
    pub fn alloc_utf16(&mut self, units: &[u16]) -> StrId {
        match String::from_utf16(units) {
            Ok(s) => self.alloc_string(s),
            Err(_) => self.alloc_unpaired_string(units.into()),
        }
    }

    pub(crate) fn alloc_unpaired_string(&mut self, units: Rc<[u16]>) -> StrId {
        let sid = self.alloc_string(String::from_utf16_lossy(&units));
        self.charge_heap(size_of_val(&*units));
        self.unpaired_strings.insert(sid, units);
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
        self.alloc_string_raw(JsString::from_owned_with_ascii(s, is_ascii, false))
    }

    /// Allocates a runtime string from a borrowed slice without interning so
    /// dynamic strings stay garbage-collectible and avoid `intern_map` probes.
    #[inline]
    pub fn alloc_str(&mut self, s: &str) -> StrId {
        if s.is_empty() {
            return self.well_known.empty;
        }
        let is_ascii = simd_str::is_ascii(s.as_bytes());
        self.alloc_str_with_ascii(s, is_ascii)
    }

    /// Allocates a runtime string from a borrowed slice when ASCII status is already known.
    #[inline]
    pub fn alloc_str_with_ascii(&mut self, s: &str, is_ascii: bool) -> StrId {
        let len = s.len();
        if len == 0 {
            return self.well_known.empty;
        }
        if len <= STRING_ARENA_MAX_LEN {
            let (dst, chunk_id) = self.string_arena.alloc_bytes(len);
            // SAFETY: `dst` points to `len` freshly bump-allocated bytes disjoint from `s`.
            unsafe {
                copy_short_nonoverlapping(s.as_ptr(), dst.as_ptr(), len);
            }
            return self
                .alloc_arena_string_raw(JsString::from_arena(dst, len, chunk_id, is_ascii, false));
        }
        self.alloc_string_raw(JsString::from_owned_bytes(s.as_bytes(), is_ascii, false))
    }

    /// Allocates a new string by concatenating two valid UTF-8 byte slices directly
    /// into [`StringArena`] when `a_len + b_len <= STRING_ARENA_MAX_LEN`.
    ///
    /// # Safety
    /// - `a_ptr..a_ptr+a_len` and `b_ptr..b_ptr+b_len` must be valid readable UTF-8
    ///   byte ranges that remain valid across `self.string_arena` and `self.strings`
    ///   growth (e.g. stack buffers or existing `JsString` backing buffers).
    /// - `is_ascii` must accurately reflect whether all concatenated bytes are `< 0x80`.
    #[inline]
    pub(crate) unsafe fn alloc_concat_two_raw_inner<const CHECK_LIMITS: bool>(
        &mut self,
        a_id: StrId,
        a_ptr: *const u8,
        a_len: usize,
        b_ptr: *const u8,
        b_len: usize,
        is_ascii: bool,
    ) -> StrId {
        debug_assert!(a_len.saturating_add(b_len) <= MAX_STRING_BYTES);
        let total = a_len + b_len;
        if total == 0 {
            return self.well_known.empty;
        }
        if total <= STRING_ARENA_MAX_LEN {
            let (dst, chunk_id) = self.string_arena.alloc_bytes(total);
            // SAFETY: `dst` points to `total` freshly bump-allocated bytes disjoint from
            // `a_ptr` and `b_ptr`.
            unsafe {
                copy_short_nonoverlapping(a_ptr, dst.as_ptr(), a_len);
                copy_short_nonoverlapping(b_ptr, dst.as_ptr().add(a_len), b_len);
            }
            return self.alloc_arena_string_raw_inner::<CHECK_LIMITS>(JsString::from_arena(
                dst, total, chunk_id, is_ascii, false,
            ));
        }
        // SAFETY: `b_ptr..b_ptr+b_len` is valid UTF-8 and stays valid while the buffer
        // is allocated, and `write` initializes exactly `b_len` bytes.
        unsafe {
            self.alloc_concat_append(a_id, b_len, is_ascii, |dst| {
                core::ptr::copy_nonoverlapping(b_ptr, dst, b_len);
            })
        }
    }

    /// Allocates the string `a` followed by `tail_len` bytes that `write` produces, for
    /// a result longer than [`STRING_ARENA_MAX_LEN`].
    ///
    /// The result shares the buffer of `a` when `a` ends at the used end of the buffer
    /// and the buffer has room, so appending to a string in a loop does not copy it.
    /// Otherwise the result gets a new buffer. The new buffer has room for further
    /// appends when `a` is already the result of an append.
    ///
    /// # Safety
    /// - `write` must initialize exactly `tail_len` bytes starting at its argument, and
    ///   those bytes must be valid UTF-8 that begins at a character boundary.
    /// - `is_ascii` must accurately reflect whether all result bytes are `< 0x80`.
    #[cold]
    #[inline(never)]
    unsafe fn alloc_concat_append(
        &mut self,
        a_id: StrId,
        tail_len: usize,
        is_ascii: bool,
        write: impl FnOnce(*mut u8),
    ) -> StrId {
        let a = self.get_string(a_id);
        let (a_ptr, a_len, a_shared) = (a.ptr, a.len(), a.is_shared());
        let a_buf = a_shared.then(|| a.shared_id());
        let total = a_len.checked_add(tail_len).expect("string length overflow");
        u32::try_from(total).expect("string length exceeds u32::MAX");
        if let Some(buf_id) = a_buf {
            // SAFETY: `a_ptr + a_len` is the end of the bytes of `a`.
            let end = unsafe { a_ptr.as_ptr().add(a_len) };
            if let Some(dst) = self.shared_strings.try_extend(buf_id, end, tail_len) {
                write(dst.as_ptr());
                self.charge_alloc::<JsString>(tail_len);
                return self.place_string(JsString::from_shared(a_ptr, total, buf_id, is_ascii));
            }
        }
        // Room for the next appends, so that building a string piece by piece
        // reallocates a number of times that is logarithmic in its length.
        let spare = if a_shared {
            (total / 2).min(MAX_SHARED_SPARE)
        } else {
            0
        };
        let cap = total + spare;
        let (buf_id, base) = self.shared_strings.alloc(cap);
        // SAFETY: The buffer has `cap >= total` bytes and is disjoint from `a`.
        unsafe {
            core::ptr::copy_nonoverlapping(a_ptr.as_ptr(), base.as_ptr(), a_len);
            write(base.as_ptr().add(a_len));
        }
        self.shared_strings.set_used(buf_id, total);
        self.charge_alloc::<JsString>(cap);
        self.place_string(JsString::from_shared(base, total, buf_id, is_ascii))
    }

    /// Allocates a new string by concatenating `sa_id` with base-10 `n` directly
    /// into [`StringArena`] without an intermediate stack buffer or `memcpy` call.
    #[inline]
    pub fn alloc_concat_str_i32(&mut self, sa_id: StrId, n: i32) -> Option<StrId> {
        self.alloc_concat_str_i32_inner::<true>(sa_id, n)
    }

    /// No-limits AOT fast path for concatenating `sa_id` with base-10 `n`.
    #[inline]
    pub fn alloc_concat_str_i32_no_limits(&mut self, sa_id: StrId, n: i32) -> Option<StrId> {
        self.alloc_concat_str_i32_inner::<false>(sa_id, n)
    }

    #[inline(always)]
    pub(crate) fn alloc_concat_str_i32_inner<const CHECK_LIMITS: bool>(
        &mut self,
        sa_id: StrId,
        n: i32,
    ) -> Option<StrId> {
        let sa = self.get_string(sa_id);
        let a_len = sa.len();
        let is_ascii = sa.is_ascii();
        if !is_ascii && let Some(units) = self.unpaired_units(sa_id) {
            if a_len > MAX_STRING_BYTES - I32_DECIMAL_MAX_LEN {
                return None;
            }
            let joined = units
                .iter()
                .copied()
                .chain(n.to_string().encode_utf16())
                .collect();
            return Some(self.alloc_unpaired_string(joined));
        }
        let a_ptr = sa.as_bytes().as_ptr();
        if a_len <= STRING_ARENA_MAX_LEN - 11 && a_len + 11 <= self.string_arena.cur_rem {
            let dst = self.string_arena.cur_ptr;
            // SAFETY: `a_ptr` points into a fixed owned/arena buffer disjoint from
            // the unallocated arena tail `dst..dst.add(cur_rem)`. Because
            // `a_len + 11 <= cur_rem`, `dst..dst.add(a_len + 11)` is non-null and
            // writable within the current chunk, and `num_len` is in `1..=11`.
            let (total, chunk_id, dst_nn) = unsafe {
                copy_short_nonoverlapping(a_ptr, dst, a_len);
                let num_out = &mut *dst.add(a_len).cast::<[MaybeUninit<u8>; 11]>();
                let num_len = sje_value::write_i32_forward(n, num_out);
                let total = a_len + num_len;
                self.string_arena.cur_ptr = dst.add(total);
                self.string_arena.cur_rem -= total;
                self.string_arena.cur_live_count += 1;
                self.string_arena.cur_live_bytes += total as u32;
                (
                    total,
                    self.string_arena.cur_chunk_id,
                    NonNull::new_unchecked(dst),
                )
            };
            return Some(
                self.alloc_arena_string_raw_inner::<CHECK_LIMITS>(JsString::from_arena(
                    dst_nn, total, chunk_id, is_ascii, false,
                )),
            );
        }
        // SAFETY: `a_ptr..a_ptr.add(a_len)` remains valid until the slow path finishes
        // copying because no GC or arena compaction runs inside this call.
        unsafe { self.alloc_concat_str_i32_slow::<CHECK_LIMITS>(sa_id, a_ptr, a_len, is_ascii, n) }
    }

    #[cold]
    #[inline(never)]
    unsafe fn alloc_concat_str_i32_slow<const CHECK_LIMITS: bool>(
        &mut self,
        a_id: StrId,
        a_ptr: *const u8,
        a_len: usize,
        is_ascii: bool,
        n: i32,
    ) -> Option<StrId> {
        let num_len = sje_value::i32_decimal_len(n);
        let total = a_len
            .checked_add(num_len)
            .filter(|&t| t <= MAX_STRING_BYTES)?;
        if total <= STRING_ARENA_MAX_LEN {
            let (dst, chunk_id) = self.string_arena.alloc_bytes(total);
            // SAFETY: Caller guarantees `a_ptr` points into a fixed owned/arena buffer
            // disjoint from `dst`, and `dst..dst.add(total)` has `a_len + num_len`
            // writable bytes with `num_out.len() == i32_decimal_len(n)`.
            unsafe {
                copy_short_nonoverlapping(a_ptr, dst.as_ptr(), a_len);
                let num_out = core::slice::from_raw_parts_mut(
                    dst.as_ptr().add(a_len).cast::<MaybeUninit<u8>>(),
                    num_len,
                );
                sje_value::write_i32_exact_unchecked(n, num_out);
            }
            return Some(
                self.alloc_arena_string_raw_inner::<CHECK_LIMITS>(JsString::from_arena(
                    dst, total, chunk_id, is_ascii, false,
                )),
            );
        }
        if !CHECK_LIMITS {
            debug_assert!(self.execution.is_none());
        }
        // SAFETY: `write` initializes the `num_len` digits of `n`, which are ASCII.
        Some(unsafe {
            self.alloc_concat_append(a_id, num_len, is_ascii, |dst| {
                let num_out =
                    core::slice::from_raw_parts_mut(dst.cast::<MaybeUninit<u8>>(), num_len);
                sje_value::write_i32_exact_unchecked(n, num_out);
            })
        })
    }

    /// Allocates a new string by concatenating base-10 `n` with `sb_id` directly
    /// into [`StringArena`] without an intermediate stack buffer or `memcpy` call.
    #[inline]
    pub fn alloc_concat_i32_str(&mut self, n: i32, sb_id: StrId) -> Option<StrId> {
        self.alloc_concat_i32_str_inner::<true>(n, sb_id)
    }

    /// No-limits AOT fast path for concatenating base-10 `n` with `sb_id`.
    #[inline]
    pub fn alloc_concat_i32_str_no_limits(&mut self, n: i32, sb_id: StrId) -> Option<StrId> {
        self.alloc_concat_i32_str_inner::<false>(n, sb_id)
    }

    #[inline(always)]
    pub(crate) fn alloc_concat_i32_str_inner<const CHECK_LIMITS: bool>(
        &mut self,
        n: i32,
        sb_id: StrId,
    ) -> Option<StrId> {
        let sb = self.get_string(sb_id);
        let b_len = sb.len();
        let is_ascii = sb.is_ascii();
        if !is_ascii && let Some(units) = self.unpaired_units(sb_id) {
            if b_len > MAX_STRING_BYTES - I32_DECIMAL_MAX_LEN {
                return None;
            }
            let joined = n
                .to_string()
                .encode_utf16()
                .chain(units.iter().copied())
                .collect();
            return Some(self.alloc_unpaired_string(joined));
        }
        let b_ptr = sb.as_bytes().as_ptr();
        if b_len <= STRING_ARENA_MAX_LEN - 11 && b_len + 11 <= self.string_arena.cur_rem {
            let dst = self.string_arena.cur_ptr;
            // SAFETY: `b_ptr` points into a fixed owned/arena buffer disjoint from
            // the unallocated arena tail `dst..dst.add(cur_rem)`. Because
            // `b_len + 11 <= cur_rem`, `dst..dst.add(b_len + 11)` is non-null and
            // writable within the current chunk, and `num_len` is in `1..=11`.
            let (total, chunk_id, dst_nn) = unsafe {
                let num_out = &mut *dst.cast::<[MaybeUninit<u8>; 11]>();
                let num_len = sje_value::write_i32_forward(n, num_out);
                copy_short_nonoverlapping(b_ptr, dst.add(num_len), b_len);
                let total = num_len + b_len;
                self.string_arena.cur_ptr = dst.add(total);
                self.string_arena.cur_rem -= total;
                self.string_arena.cur_live_count += 1;
                self.string_arena.cur_live_bytes += total as u32;
                (
                    total,
                    self.string_arena.cur_chunk_id,
                    NonNull::new_unchecked(dst),
                )
            };
            return Some(
                self.alloc_arena_string_raw_inner::<CHECK_LIMITS>(JsString::from_arena(
                    dst_nn, total, chunk_id, is_ascii, false,
                )),
            );
        }
        // SAFETY: `b_ptr..b_ptr.add(b_len)` remains valid until the slow path finishes
        // copying because no GC or arena compaction runs inside this call.
        unsafe { self.alloc_concat_i32_str_slow::<CHECK_LIMITS>(n, b_ptr, b_len, is_ascii) }
    }

    #[cold]
    #[inline(never)]
    unsafe fn alloc_concat_i32_str_slow<const CHECK_LIMITS: bool>(
        &mut self,
        n: i32,
        b_ptr: *const u8,
        b_len: usize,
        is_ascii: bool,
    ) -> Option<StrId> {
        let num_len = sje_value::i32_decimal_len(n);
        let total = num_len
            .checked_add(b_len)
            .filter(|&t| t <= MAX_STRING_BYTES)?;
        if total <= STRING_ARENA_MAX_LEN {
            let (dst, chunk_id) = self.string_arena.alloc_bytes(total);
            // SAFETY: Caller guarantees `b_ptr` points into a fixed owned/arena buffer
            // disjoint from `dst`, and `dst..dst.add(total)` has `num_len + b_len`
            // writable bytes with `num_out.len() == i32_decimal_len(n)`.
            unsafe {
                let num_out = core::slice::from_raw_parts_mut(
                    dst.as_ptr().cast::<MaybeUninit<u8>>(),
                    num_len,
                );
                sje_value::write_i32_exact_unchecked(n, num_out);
                copy_short_nonoverlapping(b_ptr, dst.as_ptr().add(num_len), b_len);
            }
            return Some(
                self.alloc_arena_string_raw_inner::<CHECK_LIMITS>(JsString::from_arena(
                    dst, total, chunk_id, is_ascii, false,
                )),
            );
        }
        if !CHECK_LIMITS {
            debug_assert!(self.execution.is_none());
        }
        Some(self.alloc_concat_i32_str_large(n, num_len, b_ptr, b_len, total, is_ascii))
    }

    #[cold]
    #[inline(never)]
    fn alloc_concat_i32_str_large(
        &mut self,
        n: i32,
        num_len: usize,
        b_ptr: *const u8,
        b_len: usize,
        total: usize,
        is_ascii: bool,
    ) -> StrId {
        let mut out = Vec::<u8>::with_capacity(total);
        // SAFETY: `out` has capacity >= `total`, `num_out.len() == i32_decimal_len(n)`,
        // and both parts are valid UTF-8.
        unsafe {
            let dst = out.as_mut_ptr();
            let num_out = core::slice::from_raw_parts_mut(dst.cast::<MaybeUninit<u8>>(), num_len);
            sje_value::write_i32_exact_unchecked(n, num_out);
            core::ptr::copy_nonoverlapping(b_ptr, dst.add(num_len), b_len);
            out.set_len(total);
            let s = String::from_utf8_unchecked(out);
            self.alloc_string_with_ascii(s, is_ascii)
        }
    }

    /// Allocates an ASCII-lowercased copy of `sid` directly into [`StringArena`]
    /// for short strings or an exact-capacity owned buffer for long strings.
    #[inline]
    pub(crate) fn alloc_ascii_lowercase(&mut self, sid: StrId) -> StrId {
        let js_str = self.get_string(sid);
        debug_assert!(js_str.is_ascii());
        let len = js_str.len();
        if len == 0 {
            return self.well_known.empty;
        }
        let src_ptr = js_str.as_bytes().as_ptr();
        if len <= STRING_ARENA_MAX_LEN {
            let (dst, chunk_id) = self.string_arena.alloc_bytes(len);
            // SAFETY: `src_ptr..src_ptr+len` is an existing immutable string in an owned
            // box or earlier arena region disjoint from the freshly bump-allocated `dst`.
            unsafe {
                let src = core::slice::from_raw_parts(src_ptr, len);
                let out =
                    core::slice::from_raw_parts_mut(dst.as_ptr().cast::<MaybeUninit<u8>>(), len);
                simd_str::to_ascii_lowercase_into(src, out);
            }
            return self
                .alloc_arena_string_raw(JsString::from_arena(dst, len, chunk_id, true, false));
        }
        let lowered = simd_str::to_ascii_lowercase(js_str.as_bytes());
        // SAFETY: ASCII lowercase preserves valid UTF-8.
        let out = unsafe { String::from_utf8_unchecked(lowered) };
        self.alloc_string_with_ascii(out, true)
    }

    /// Allocates an ASCII-uppercased copy of `sid` directly into [`StringArena`]
    /// for short strings or an exact-capacity owned buffer for long strings.
    #[inline]
    pub(crate) fn alloc_ascii_uppercase(&mut self, sid: StrId) -> StrId {
        let js_str = self.get_string(sid);
        debug_assert!(js_str.is_ascii());
        let len = js_str.len();
        if len == 0 {
            return self.well_known.empty;
        }
        let src_ptr = js_str.as_bytes().as_ptr();
        if len <= STRING_ARENA_MAX_LEN {
            let (dst, chunk_id) = self.string_arena.alloc_bytes(len);
            // SAFETY: `src_ptr..src_ptr+len` is an existing immutable string in an owned
            // box or earlier arena region disjoint from the freshly bump-allocated `dst`.
            unsafe {
                let src = core::slice::from_raw_parts(src_ptr, len);
                let out =
                    core::slice::from_raw_parts_mut(dst.as_ptr().cast::<MaybeUninit<u8>>(), len);
                simd_str::to_ascii_uppercase_into(src, out);
            }
            return self
                .alloc_arena_string_raw(JsString::from_arena(dst, len, chunk_id, true, false));
        }
        let uppered = simd_str::to_ascii_uppercase(js_str.as_bytes());
        // SAFETY: ASCII uppercase preserves valid UTF-8.
        let out = unsafe { String::from_utf8_unchecked(uppered) };
        self.alloc_string_with_ascii(out, true)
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
                simd_str::find_byte(hay.as_bytes(), delim).map(|pos| (pos, hay.is_ascii()))
            };
            return match first {
                None => vec![JsValue::from_str_id(hay_id)],
                Some((0, _)) => vec![JsValue::from_str_id(self.well_known.empty)],
                Some((pos, src_is_ascii)) => {
                    let hay_js_str = self.strings[hay_id.index()].take().expect("valid StrId");
                    let part = &hay_js_str.as_str()[..pos];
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
            let bytes = hay.as_bytes();
            if limit > 256 {
                let delim_count = simd_str::count_byte(bytes, delim);
                if delim_count == 0 {
                    return vec![JsValue::from_str_id(hay_id)];
                }
                let part_count = delim_count.saturating_add(1).min(limit);
                let max_non_empty = bytes.len().saturating_sub(delim_count).min(part_count);
                let reserve = max_non_empty.saturating_sub(self.free_strings.len());
                (part_count, reserve)
            } else {
                (limit.min(bytes.len() + 1), 0)
            }
        };
        if reserve_strings > 0 {
            self.strings.reserve(reserve_strings);
        }

        let hay_js_str = self.strings[hay_id.index()].take().expect("valid StrId");
        let src_is_ascii = hay_js_str.is_ascii();
        let hay = hay_js_str.as_str();
        let mut parts = Vec::with_capacity(initial_cap);
        let mut start = 0usize;

        if src_is_ascii && self.free_strings.is_empty() {
            const BATCH_CAP: usize = 128;

            #[inline(never)]
            fn flush_ascii_split_batch(
                bytes: &[u8],
                batch: &[usize],
                start: &mut usize,
                strings: &mut Vec<Option<JsString>>,
                string_arena: &mut StringArena,
                parts: &mut Vec<JsValue>,
                empty_val: JsValue,
            ) {
                let n = batch.len();
                parts.reserve(n);
                let mut cur_start = *start;
                let mut str_len = strings.len();
                if strings.capacity() - str_len < n {
                    let mut non_empty = 0usize;
                    let mut probe = cur_start;
                    for &pos in batch {
                        if pos > probe {
                            non_empty += 1;
                        }
                        probe = pos + 1;
                    }
                    strings.reserve(non_empty);
                }
                let mut part_len = parts.len();
                let mut cur_ptr = string_arena.cur_ptr;
                let mut cur_rem = string_arena.cur_rem;
                let mut cur_chunk_id = string_arena.cur_chunk_id;
                let mut cur_live_count = string_arena.cur_live_count;
                let mut cur_live_bytes = string_arena.cur_live_bytes;
                // SAFETY: `parts` has spare capacity for `n` elements, `strings` has spare
                // capacity for every non-empty slice in `batch`, every `pos` in `batch` was
                // yielded in ascending order within `bytes`, and every subslice of an ASCII
                // string is valid UTF-8.
                unsafe {
                    let str_ptr = strings.as_mut_ptr();
                    let part_ptr = parts.as_mut_ptr();
                    for &pos in batch {
                        let slice = bytes.get_unchecked(cur_start..pos);
                        let slen = slice.len();
                        let val = if slen == 0 {
                            empty_val
                        } else {
                            let id = StrId(str_len as u32);
                            let js_str = if slen <= STRING_ARENA_MAX_LEN {
                                let (dst, cid) = if slen <= cur_rem {
                                    let p = cur_ptr;
                                    cur_ptr = p.add(slen);
                                    cur_rem -= slen;
                                    cur_live_count += 1;
                                    cur_live_bytes += slen as u32;
                                    (NonNull::new_unchecked(p), cur_chunk_id)
                                } else {
                                    string_arena.cur_ptr = cur_ptr;
                                    string_arena.cur_rem = cur_rem;
                                    string_arena.cur_chunk_id = cur_chunk_id;
                                    string_arena.cur_live_count = cur_live_count;
                                    string_arena.cur_live_bytes = cur_live_bytes;
                                    let res = string_arena.alloc_bytes_slow(slen);
                                    cur_ptr = string_arena.cur_ptr;
                                    cur_rem = string_arena.cur_rem;
                                    cur_chunk_id = string_arena.cur_chunk_id;
                                    cur_live_count = string_arena.cur_live_count;
                                    cur_live_bytes = string_arena.cur_live_bytes;
                                    res
                                };
                                copy_short_nonoverlapping(slice.as_ptr(), dst.as_ptr(), slen);
                                JsString::from_arena(dst, slen, cid, true, false)
                            } else {
                                JsString::from_owned_bytes(slice, true, false)
                            };
                            str_ptr.add(str_len).write(Some(js_str));
                            str_len += 1;
                            JsValue::from_str_id(id)
                        };
                        part_ptr.add(part_len).write(val);
                        part_len += 1;
                        cur_start = pos + 1;
                    }
                    strings.set_len(str_len);
                    parts.set_len(part_len);
                }
                string_arena.cur_ptr = cur_ptr;
                string_arena.cur_rem = cur_rem;
                string_arena.cur_chunk_id = cur_chunk_id;
                string_arena.cur_live_count = cur_live_count;
                string_arena.cur_live_bytes = cur_live_bytes;
                *start = cur_start;
            }

            let empty_val = JsValue::from_str_id(self.well_known.empty);
            let strings = &mut self.strings;
            let string_arena = &mut self.string_arena;
            let start_len = strings.len();
            let bytes = hay.as_bytes();
            let mut batch = [0usize; BATCH_CAP];
            let mut batch_len = 0usize;
            let mut remaining = limit;

            simd_str::for_each_byte(bytes, delim, |pos| {
                debug_assert!(batch_len < BATCH_CAP);
                // SAFETY: `batch_len` is reset to `0` whenever it reaches `BATCH_CAP`.
                unsafe {
                    *batch.get_unchecked_mut(batch_len) = pos;
                }
                batch_len += 1;
                remaining -= 1;
                if batch_len == BATCH_CAP {
                    flush_ascii_split_batch(
                        bytes,
                        &batch,
                        &mut start,
                        strings,
                        string_arena,
                        &mut parts,
                        empty_val,
                    );
                    batch_len = 0;
                }
                remaining > 0
            });

            if parts.is_empty() && batch_len == 0 {
                strings[hay_id.index()] = Some(hay_js_str);
                parts.push(JsValue::from_str_id(hay_id));
                return parts;
            }

            if batch_len > 0 {
                flush_ascii_split_batch(
                    bytes,
                    &batch[..batch_len],
                    &mut start,
                    strings,
                    string_arena,
                    &mut parts,
                    empty_val,
                );
            }

            let copied_bytes = if parts.len() < limit {
                let tail = &bytes[start..];
                let val = if tail.is_empty() {
                    empty_val
                } else {
                    let id = StrId(strings.len() as u32);
                    let js_str = if tail.len() <= STRING_ARENA_MAX_LEN {
                        let (dst, cid) = string_arena.alloc_bytes(tail.len());
                        // SAFETY: `dst` points to `tail.len()` freshly bump-allocated bytes.
                        unsafe {
                            copy_short_nonoverlapping(tail.as_ptr(), dst.as_ptr(), tail.len());
                        }
                        JsString::from_arena(dst, tail.len(), cid, true, false)
                    } else {
                        JsString::from_owned_bytes(tail, true, false)
                    };
                    strings.push(Some(js_str));
                    JsValue::from_str_id(id)
                };
                parts.push(val);
                bytes.len() - (parts.len() - 1)
            } else {
                start - parts.len()
            };

            let allocated = strings.len() - start_len;
            self.charge_heap(
                allocated
                    .saturating_mul(size_of::<JsString>())
                    .saturating_add(copied_bytes),
            );
            self.alloc_since_gc = self
                .alloc_since_gc
                .saturating_add(allocated)
                .saturating_add(copied_bytes / GC_BYTES_PER_UNIT);
        } else {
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
        }

        self.strings[hay_id.index()] = Some(hay_js_str);
        parts
    }

    /// Splits a heap string into individual character strings without cloning the haystack.
    pub fn split_string_chars(&mut self, hay_id: StrId, limit: usize) -> Vec<JsValue> {
        debug_assert!(limit > 0);
        let hay_js_str = self.strings[hay_id.index()].take().expect("valid StrId");
        let hay = hay_js_str.as_str();
        if hay.is_empty() {
            self.strings[hay_id.index()] = Some(hay_js_str);
            return Vec::new();
        }
        let parts = if hay_js_str.is_ascii() {
            let count = hay.len().min(limit);
            let mut parts = Vec::with_capacity(count);
            for i in 0..count {
                let id = self.alloc_str_with_ascii(&hay[i..i + 1], true);
                parts.push(JsValue::from_str_id(id));
            }
            parts
        } else {
            // Elements are UTF-16 code units, so a supplementary character gives two.
            let mut parts = Vec::new();
            if let Some(units) = self.unpaired_strings.get(&hay_id).cloned() {
                for &unit in units.iter().take(limit) {
                    let id = self.alloc_utf16(&[unit]);
                    parts.push(JsValue::from_str_id(id));
                }
            } else {
                let mut buf = [0u8; 4];
                for ch in hay.chars() {
                    if ch.len_utf16() == 1 {
                        let s = ch.encode_utf8(&mut buf);
                        let id = self.alloc_str_with_ascii(s, ch.is_ascii());
                        parts.push(JsValue::from_str_id(id));
                    } else {
                        for &unit in ch.encode_utf16(&mut [0; 2]).iter() {
                            parts.push(JsValue::from_str_id(self.alloc_utf16(&[unit])));
                        }
                    }
                    if parts.len() >= limit {
                        parts.truncate(limit);
                        break;
                    }
                }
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
        let src_is_ascii = hay_js_str.is_ascii();
        let hay = hay_js_str.as_str();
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

    /// Calls `f` with the function prototype index of every live closure and of every
    /// suspended generator or async function. A prototype that no call reports cannot start
    /// running again, unless a running frame uses it.
    pub fn for_each_live_proto_id(&self, mut f: impl FnMut(u32)) {
        for closure in self.closures.iter().flatten() {
            f(closure.proto_id);
        }
        for object in self.objects.iter().flatten() {
            if let Some(ExoticObject::Generator(state)) = object.exotic() {
                f(state.proto_id);
            }
        }
    }

    /// Sets the base number of allocation units between collections.
    ///
    /// Collections of a large live heap start later than this; see
    /// [`Heap::gc_threshold`].
    pub fn set_gc_threshold(&mut self, units: usize) {
        self.gc_threshold = units;
        self.gc_threshold_base = units;
    }

    /// Charges `bytes` of container growth as GC pressure without counting an
    /// allocation, so many small appends add up to whole GC units.
    #[inline(always)]
    pub fn charge_gc_growth(&mut self, bytes: usize) {
        self.gc_growth_bytes = self.gc_growth_bytes.saturating_add(bytes);
        if self.gc_growth_bytes >= GC_BYTES_PER_UNIT {
            self.alloc_since_gc = self
                .alloc_since_gc
                .saturating_add(self.gc_growth_bytes / GC_BYTES_PER_UNIT);
            self.gc_growth_bytes %= GC_BYTES_PER_UNIT;
        }
    }

    /// Charges a new `Map` entry against the execution limits and the GC trigger.
    #[inline]
    pub(crate) fn charge_map_entry(&mut self) {
        self.charge_heap(size_of::<Option<(JsValue, JsValue)>>());
        self.charge_gc_growth(
            size_of::<Option<(JsValue, JsValue)>>() + size_of::<(CollectionKey, usize)>(),
        );
    }

    /// Charges a new `Set` entry against the execution limits and the GC trigger.
    #[inline]
    pub(crate) fn charge_set_entry(&mut self) {
        self.charge_heap(size_of::<Option<JsValue>>());
        self.charge_gc_growth(size_of::<Option<JsValue>>() + size_of::<(CollectionKey, usize)>());
    }

    /// Charges extra GC pressure proportional to a variable-size byte allocation.
    #[inline(always)]
    pub(crate) fn charge_buffer_growth(&mut self, byte_len: usize) -> JsResult<()> {
        self.charge_heap(byte_len);
        self.check_execution()?;
        self.alloc_since_gc = self
            .alloc_since_gc
            .saturating_add(byte_len / GC_BYTES_PER_UNIT);
        Ok(())
    }

    /// Charges one allocation plus extra GC pressure proportional to `byte_len`.
    #[inline(always)]
    fn charge_alloc<T>(&mut self, byte_len: usize) {
        self.charge_heap(size_of::<T>().saturating_add(byte_len));
        self.alloc_since_gc = self
            .alloc_since_gc
            .saturating_add(1 + byte_len / GC_BYTES_PER_UNIT);
    }

    /// Registers an arena-backed `JsString` (whose length is always `< GC_BYTES_PER_UNIT`).
    #[inline]
    fn alloc_arena_string_raw(&mut self, js_str: JsString) -> StrId {
        self.alloc_arena_string_raw_inner::<true>(js_str)
    }

    #[inline(always)]
    fn alloc_arena_string_raw_inner<const CHECK_LIMITS: bool>(
        &mut self,
        js_str: JsString,
    ) -> StrId {
        debug_assert!(js_str.len() < GC_BYTES_PER_UNIT);
        if CHECK_LIMITS {
            self.charge_heap(size_of::<JsString>().saturating_add(js_str.len()));
        } else {
            debug_assert!(self.execution.is_none());
        }
        self.alloc_since_gc = self.alloc_since_gc.saturating_add(1);
        if let Some(slot) = self.free_strings.pop() {
            self.strings[slot as usize] = Some(js_str);
            StrId(slot)
        } else {
            let id = StrId(self.strings.len() as u32);
            self.strings.push(Some(js_str));
            id
        }
    }

    #[inline]
    fn alloc_string_raw(&mut self, js_str: JsString) -> StrId {
        self.charge_alloc::<JsString>(js_str.len());
        self.place_string(js_str)
    }

    /// Stores `js_str` in a free or new string slot without charging it.
    #[inline]
    fn place_string(&mut self, js_str: JsString) -> StrId {
        if let Some(slot) = self.free_strings.pop() {
            self.strings[slot as usize] = Some(js_str);
            StrId(slot)
        } else {
            let id = StrId(self.strings.len() as u32);
            self.strings.push(Some(js_str));
            id
        }
    }

    #[cfg(test)]
    pub(crate) fn shared_string_buffers(&self) -> usize {
        self.shared_strings.len()
    }

    #[cfg(test)]
    pub(crate) fn string_arena_active_chunks(&self) -> usize {
        self.string_arena.active_chunk_count()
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
        a == b
            || (self.get_str(a) == self.get_str(b)
                && (self.unpaired_strings.is_empty()
                    || self.unpaired_units(a) == self.unpaired_units(b)))
    }

    /// Allocates a new plain object inheriting from `Object.prototype`.
    #[inline]
    pub fn alloc_object(&mut self) -> ObjId {
        self.alloc_object_with_proto(Some(self.protos.object_proto))
    }

    /// Allocates an ordinary object that owns a Rust payload until collection.
    pub fn alloc_host_object<T: 'static>(&mut self, data: Rc<T>) -> ObjId {
        let object = self.alloc_object();
        self.get_object_mut(object).rare_mut().host_data = Some(data);
        object
    }

    /// Recovers a payload only from an object with the requested Rust type.
    pub fn host_data<T: 'static>(&self, value: JsValue) -> Option<Rc<T>> {
        let data = self
            .get_object(value.as_obj_id()?)
            .rare()?
            .host_data
            .as_ref()?;
        data.clone().downcast().ok()
    }

    /// Returns the native call slots of a built-in function object.
    #[inline]
    pub fn native_call_slots(&self, oid: ObjId) -> Option<NativeCallSlots> {
        self.get_object(oid).rare()?.native_call
    }

    /// Makes `ctor` a built-in function object with the native behavior in
    /// `slots`.
    ///
    /// The object gets own `length` and `name` properties from `slots.call`.
    /// Its `[[Prototype]]` is `Function.prototype`, except for
    /// `Function.prototype` itself, which inherits from `Object.prototype`.
    /// When `proto` is given, `ctor.prototype` and `proto.constructor` link the
    /// two objects with the attributes of built-in constructors.
    pub fn init_builtin_function(
        &mut self,
        ctor: ObjId,
        slots: NativeCallSlots,
        proto: Option<ObjId>,
    ) {
        self.get_object_mut(ctor).rare_mut().native_call = Some(slots);
        if ctor != self.protos.function_proto {
            self.set_object_prototype(ctor, Some(self.protos.function_proto));
        }
        let entry = self.native_fn(slots.call);
        let props = [
            (
                self.well_known.length,
                JsValue::from_i32(i32::from(entry.arity)),
            ),
            (self.well_known.name, JsValue::from_str_id(entry.name)),
        ];
        for (key, value) in props {
            self.object_define_own_property(
                ctor,
                PropKey::Str(key),
                Some(value),
                Some(false),
                None,
                None,
                Some(false),
                Some(true),
            )
            .expect("defining a built-in function property succeeds");
        }
        if let Some(proto) = proto {
            self.object_define_own_property(
                ctor,
                PropKey::Str(self.well_known.prototype),
                Some(JsValue::from_obj_id(proto)),
                Some(false),
                None,
                None,
                Some(false),
                Some(false),
            )
            .expect("defining a built-in constructor prototype succeeds");
            self.object_define_own_property(
                proto,
                PropKey::Str(self.well_known.constructor),
                Some(JsValue::from_obj_id(ctor)),
                Some(true),
                None,
                None,
                Some(false),
                Some(true),
            )
            .expect("defining a built-in prototype constructor succeeds");
        }
    }

    /// Allocates a new object with an explicit prototype.
    #[inline]
    pub fn alloc_object_with_proto(&mut self, prototype: Option<ObjId>) -> ObjId {
        self.alloc_object_with_proto_value(prototype.map_or(JsValue::NULL, JsValue::from_obj_id))
    }

    /// Allocates a new object whose `[[Prototype]]` is `prototype`: `null` or an object-like
    /// value, including an array, `Map`, `Set`, or function.
    pub fn alloc_object_with_proto_value(&mut self, prototype: JsValue) -> ObjId {
        debug_assert!(prototype.is_null() || prototype.is_object_like());
        self.charge_alloc::<JsObject>(0);
        let (block_id, slots_ptr) = self.slot_pool.alloc_block();
        let obj = JsObject::new_inline(prototype, block_id, slots_ptr);
        let view = FastObjectView {
            slots: slots_ptr.cast::<u64>(),
            shape_id: obj.shape_id,
            flags: 0,
        };
        self.push_object_fast(obj, view).0
    }

    #[inline(always)]
    fn push_object_fast(&mut self, obj: JsObject, view: FastObjectView) -> (ObjId, bool) {
        let len = self.objects.len();
        if (self.free_objects.len() | (len ^ self.fast_objects.len())) == 0
            && len < self.objects.capacity().min(self.fast_objects.capacity())
        {
            // SAFETY: `len == self.objects.len() == self.fast_objects.len()` and
            // `len < capacity` for both `Vec`s, so writing at `as_mut_ptr().add(len)`
            // and updating both lengths to `len + 1` is in-bounds and initialized.
            unsafe {
                self.objects.as_mut_ptr().add(len).write(Some(obj));
                self.objects.set_len(len + 1);
                self.fast_objects.as_mut_ptr().add(len).write(view);
                self.fast_objects.set_len(len + 1);
            }
            return (ObjId(len as u32), false);
        }
        self.push_object_slow(obj, view)
    }

    #[cold]
    #[inline(never)]
    fn push_object_slow(&mut self, obj: JsObject, view: FastObjectView) -> (ObjId, bool) {
        if let Some(slot) = self.free_objects.pop() {
            self.objects[slot as usize] = Some(obj);
            self.fast_objects[slot as usize] = view;
            return (ObjId(slot), false);
        }
        let grew = self.fast_objects.len() == self.fast_objects.capacity();
        let id = ObjId(self.objects.len() as u32);
        self.objects.push(Some(obj));
        self.fast_objects.push(view);
        (id, grew)
    }

    #[inline(always)]
    fn alloc_object_with_shape_inline_inner<const CHECK_LIMITS: bool>(
        &mut self,
        prototype: Option<ObjId>,
        shape_id: u32,
        values: &[JsValue],
    ) -> (ObjId, bool) {
        let len = values.len();
        debug_assert!(len <= INLINE_SLOT_CAP);
        debug_assert_eq!(self.shapes.get(shape_id).keys.len(), len);
        if CHECK_LIMITS {
            self.charge_alloc::<JsObject>(0);
        } else {
            debug_assert!(self.execution.is_none());
            self.alloc_since_gc = self.alloc_since_gc.saturating_add(1);
        }
        let (block_id, slots_ptr) = self.slot_pool.alloc_block();
        // SAFETY: `alloc_block` returns a writable block of `INLINE_SLOT_CAP` (4)
        // `JsValue` slots and every accessed index is `< len` and `< INLINE_SLOT_CAP`.
        unsafe {
            if len >= 2 {
                slots_ptr.write(*values.get_unchecked(0));
                slots_ptr.add(1).write(*values.get_unchecked(1));
                if len >= 3 {
                    slots_ptr.add(2).write(*values.get_unchecked(2));
                    if len >= 4 {
                        slots_ptr.add(3).write(*values.get_unchecked(3));
                    }
                }
            } else if len == 1 {
                slots_ptr.write(*values.get_unchecked(0));
            }
        }
        let obj = JsObject::new_inline_with_shape(
            prototype.map_or(JsValue::NULL, JsValue::from_obj_id),
            block_id,
            slots_ptr,
            shape_id,
            len as u8,
        );
        let view = FastObjectView {
            slots: slots_ptr.cast::<u64>(),
            shape_id,
            flags: 0,
        };
        self.push_object_fast(obj, view)
    }

    /// Allocates a new fast-shape object with `prototype`, pre-resolved
    /// `shape_id`, and `values` (`<= 4` slots) written directly into its inline
    /// slot block.
    #[inline(always)]
    pub fn alloc_object_with_shape_inline(
        &mut self,
        prototype: Option<ObjId>,
        shape_id: u32,
        values: &[JsValue],
    ) -> ObjId {
        self.alloc_object_with_shape_inline_inner::<true>(prototype, shape_id, values)
            .0
    }

    /// No-limits AOT fast path for [`Self::alloc_object_with_shape_inline`].
    ///
    /// Returns `(obj_id, fast_objects_grew)` so native helpers only refresh
    /// `AotContext::fast_objects_ptr` when `fast_objects` grew.
    #[inline(always)]
    pub fn alloc_object_with_shape_inline_no_limits(
        &mut self,
        prototype: Option<ObjId>,
        shape_id: u32,
        values: &[JsValue],
    ) -> (ObjId, bool) {
        self.alloc_object_with_shape_inline_inner::<false>(prototype, shape_id, values)
    }

    /// No-limits AOT fast path allocating a fast-shape object with `prototype`,
    /// pre-resolved `shape_id`, and `N` (`1 <= N <= 4`) inline slot values.
    ///
    /// Returns `(obj_id, fast_objects_grew)` so native helpers only refresh
    /// `AotContext::fast_objects_ptr` when `fast_objects` grew.
    #[inline(always)]
    pub fn alloc_object_with_shape_inline_fixed_no_limits<const N: usize>(
        &mut self,
        prototype: Option<ObjId>,
        shape_id: u32,
        values: [JsValue; N],
    ) -> (ObjId, bool) {
        debug_assert!(self.execution.is_none());
        debug_assert!((1..=INLINE_SLOT_CAP).contains(&N));
        debug_assert_eq!(self.shapes.get(shape_id).keys.len(), N);
        self.alloc_since_gc = self.alloc_since_gc.saturating_add(1);
        let (block_id, slots_ptr) = self.slot_pool.alloc_block();
        // SAFETY: `alloc_block` returns a writable block of `INLINE_SLOT_CAP` (4)
        // `JsValue` slots and `N <= INLINE_SLOT_CAP`.
        unsafe {
            for (i, &val) in values.iter().enumerate() {
                slots_ptr.add(i).write(val);
            }
        }
        let obj = JsObject::new_inline_with_shape(
            prototype.map_or(JsValue::NULL, JsValue::from_obj_id),
            block_id,
            slots_ptr,
            shape_id,
            N as u8,
        );
        let view = FastObjectView {
            slots: slots_ptr.cast::<u64>(),
            shape_id,
            flags: 0,
        };
        self.push_object_fast(obj, view)
    }

    /// Allocates a new plain fast-shape object with `N` (`1 <= N <= 4`)
    /// distinct interned string keys and initial property values in one shot.
    ///
    /// Caller must guarantee `1 <= N <= INLINE_SLOT_CAP` and that all `keys`
    /// are distinct interned `StrId`s.
    #[inline]
    pub fn alloc_object_inline_lit<const N: usize>(
        &mut self,
        keys: [StrId; N],
        values: [JsValue; N],
    ) -> ObjId {
        debug_assert!((1..=INLINE_SLOT_CAP).contains(&N));
        let shape_id = self.shapes.resolve_literal_shape(keys);
        self.charge_alloc::<JsObject>(0);
        let (block_id, slots_ptr) = self.slot_pool.alloc_block();
        // SAFETY: `slots_ptr` points to a freshly allocated `INLINE_SLOT_CAP`
        // slot block and `N <= INLINE_SLOT_CAP`.
        unsafe {
            for (i, &val) in values.iter().enumerate() {
                slots_ptr.add(i).write(val);
            }
        }
        let obj = JsObject::new_inline_with_shape(
            JsValue::from_obj_id(self.protos.object_proto),
            block_id,
            slots_ptr,
            shape_id,
            N as u8,
        );
        let view = FastObjectView {
            slots: slots_ptr.cast::<u64>(),
            shape_id,
            flags: 0,
        };
        self.push_object_fast(obj, view).0
    }

    /// Returns `true` when defining own data properties `keys` on a fresh
    /// fast-shape object inheriting from `prototype` cannot be intercepted by
    /// any prototype accessor, non-writable data property, or exotic object.
    pub fn proto_chain_allows_fast_define(&self, prototype: ObjId, keys: &[StrId]) -> bool {
        let mut cur = Some(prototype);
        let mut depth = 0usize;
        let mut may_intercept = false;
        while let Some(pid) = cur {
            if depth >= 64 {
                return false;
            }
            depth += 1;
            let proto = self.get_object(pid);
            if proto.has_exotic() {
                return false;
            }
            if keys
                .iter()
                .any(|&key| proto.may_intercept_proto_set_of(PropKey::Str(key)))
            {
                may_intercept = true;
            }
            if !proto.prototype.is_null() && !proto.prototype.is_object() {
                return false;
            }
            cur = proto.prototype.as_obj_id();
        }
        if !may_intercept {
            return true;
        }
        for &key in keys {
            if let Some((_, attrs, _)) = self.lookup_prop_in_chain(prototype, PropKey::Str(key))
                && !matches!(attrs.kind, PropKind::Data { writable: true })
            {
                return false;
            }
        }
        true
    }

    /// Computes (creating if needed) the shape ID obtained by transitioning
    /// from the empty root shape through `keys` in order.
    pub fn resolve_shape_chain(&mut self, keys: &[StrId]) -> Option<u32> {
        let mut shape_id = ShapeTable::EMPTY_SHAPE_ID;
        for &key in keys {
            let (next_shape, _) = self.shapes.transition(shape_id, key)?;
            shape_id = next_shape;
        }
        Some(shape_id)
    }
    /// Allocates a new object pre-sized for `cap` properties.
    #[inline]
    pub fn alloc_object_with_capacity(&mut self, cap: usize) -> ObjId {
        self.charge_alloc::<JsObject>(0);
        let obj = if cap <= INLINE_SLOT_CAP {
            let (block_id, slots_ptr) = self.slot_pool.alloc_block();
            JsObject::new_inline(
                JsValue::from_obj_id(self.protos.object_proto),
                block_id,
                slots_ptr,
            )
        } else {
            JsObject::new_overflow(Some(self.protos.object_proto), cap)
        };
        let view = FastObjectView {
            slots: obj.slots_ptr_u64(),
            shape_id: obj.shape_id,
            flags: 0,
        };
        self.push_object_fast(obj, view).0
    }

    /// Appends a property slot to `obj_id`, spilling from the 4-slot inline pool
    /// into `rare.overflow_slots` when needed.
    #[inline(always)]
    fn push_object_slot(&mut self, obj_id: ObjId, value: JsValue) {
        if !self.get_object_mut(obj_id).try_push_inline_slot(value) {
            self.push_object_slot_slow(obj_id, value);
        }
    }

    /// Spills an object from its 4-slot inline pool block into `rare.overflow_slots`
    /// (or appends to an already-spilled overflow `Vec`) and returns the updated
    /// `*mut u64` slot buffer pointer.
    #[cold]
    #[inline(never)]
    pub fn push_object_slot_slow(&mut self, obj_id: ObjId, value: JsValue) -> *mut u64 {
        let idx = obj_id.index();
        let obj = self.objects[idx].as_mut().expect("valid ObjId");
        let block_id = obj.inline_block;
        if block_id != NO_INLINE_BLOCK {
            let len = obj.slot_len as usize;
            let mut vec = Vec::with_capacity((len + 1).max(INLINE_SLOT_CAP * 2));
            // SAFETY: `block_id != NO_INLINE_BLOCK` guarantees `slots_ptr` points to
            // `len <= INLINE_SLOT_CAP` initialized `JsValue` elements in `self.slot_pool`.
            let existing = unsafe { core::slice::from_raw_parts(obj.slots_ptr, len) };
            vec.extend_from_slice(existing);
            vec.push(value);
            obj.inline_block = NO_INLINE_BLOCK;
            obj.inline_cap = 0;
            let slot_vec = obj.rare_mut().overflow_slots.insert(vec);
            let ptr = slot_vec.as_mut_ptr();
            let new_len = slot_vec.len();
            assert!(new_len <= u8::MAX as usize, "object shape slot overflow");
            obj.slots_ptr = ptr;
            obj.slot_len = new_len as u8;
            self.slot_pool.free_block(block_id);
            ptr.cast::<u64>()
        } else {
            let slot_vec = obj.rare_mut().overflow_slots.get_or_insert_with(Vec::new);
            slot_vec.push(value);
            let ptr = slot_vec.as_mut_ptr();
            let new_len = slot_vec.len();
            assert!(new_len <= u8::MAX as usize, "object shape slot overflow");
            obj.slots_ptr = ptr;
            obj.slot_len = new_len as u8;
            ptr.cast::<u64>()
        }
    }

    /// Refreshes `fast_objects[id]` after any layout, shape, or descriptor change.
    #[inline(always)]
    pub fn sync_object_view(&mut self, id: ObjId) {
        let idx = id.index();
        self.fast_objects[idx] = match &self.objects[idx] {
            Some(obj) => FastObjectView {
                slots: obj.slots_ptr_u64(),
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

    #[cfg(test)]
    pub(crate) fn slot_pool_stats(&self) -> (usize, u32, usize) {
        (
            self.slot_pool.chunks.len(),
            self.slot_pool.next_block,
            self.slot_pool.free_blocks.len(),
        )
    }

    /// Bumps [`Heap::proto_set_version`] (skipping `0`) to invalidate cached
    /// prototype-chain non-interception guards.
    #[inline]
    pub fn bump_proto_set_version(&mut self) {
        let next = self.proto_set_version.wrapping_add(1);
        self.proto_set_version = if next == 0 { 1 } else { next };
    }

    /// Sets the `[[Prototype]]` of `obj_id`, a new object that user code cannot reach
    /// yet. No cache depends on its prototype, so no cache is invalidated.
    pub fn init_object_prototype(&mut self, obj_id: ObjId, proto: Option<ObjId>) {
        self.get_object_mut(obj_id).prototype = proto.map_or(JsValue::NULL, JsValue::from_obj_id);
    }

    /// Updates `obj_id`'s `[[Prototype]]` link and invalidates prototype-set caches.
    #[inline]
    pub fn set_object_prototype(&mut self, obj_id: ObjId, proto: Option<ObjId>) {
        self.set_object_prototype_value(obj_id, proto.map_or(JsValue::NULL, JsValue::from_obj_id));
    }

    /// Sets an ordinary object's prototype, including a closure or native function.
    pub fn set_object_prototype_value(&mut self, obj_id: ObjId, proto: JsValue) {
        debug_assert!(proto.is_null() || proto.is_object_like());
        self.get_object_mut(obj_id).prototype = proto;
        self.bump_proto_set_version();
    }

    /// Returns the number of allocated object slab entries (including freed slots).
    #[inline]
    pub fn objects_len(&self) -> usize {
        self.objects.len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn objects_capacity(&self) -> usize {
        self.objects.capacity()
    }

    #[inline(always)]
    pub fn get_object(&self, id: ObjId) -> &JsObject {
        self.objects[id.index()].as_ref().expect("valid ObjId")
    }

    #[inline(always)]
    pub(crate) fn get_object_mut(&mut self, id: ObjId) -> &mut JsObject {
        if id == self.global_obj {
            // Any change to the global object can change the value of a global binding.
            self.bump_globals_version();
        }
        self.objects[id.index()].as_mut().expect("valid ObjId")
    }

    /// Returns a mutable reference to an object's exotic payload without
    /// exposing `&mut JsObject` outside `sje_runtime`.
    #[inline(always)]
    pub fn get_object_exotic_mut(&mut self, id: ObjId) -> Option<&mut ExoticObject> {
        self.get_object_mut(id).exotic_mut()
    }

    /// Writes `value` to an existing shape-mode property slot when the object
    /// still has `expected_shape` and fast-shape storage.
    #[inline(always)]
    pub fn set_fast_shape_slot(
        &mut self,
        id: ObjId,
        expected_shape: u32,
        slot: usize,
        value: JsValue,
    ) -> bool {
        let obj = self.get_object_mut(id);
        if obj.shape_id == expected_shape && obj.is_fast_shape() {
            obj.set_slot(slot, value);
            true
        } else {
            false
        }
    }

    /// Applies a cached fast-shape property-addition transition in place,
    /// updating both the object and `fast_objects[id]`.
    #[inline(always)]
    pub fn apply_fast_shape_transition(
        &mut self,
        id: ObjId,
        expected_proto: Option<ObjId>,
        from_shape: u32,
        to_shape: u32,
        value: JsValue,
    ) -> bool {
        let idx = id.index();
        let obj = self.get_object_mut(id);
        if obj.shape_id == from_shape
            && obj.prototype == expected_proto.map_or(JsValue::NULL, JsValue::from_obj_id)
            && obj.is_fast_shape()
        {
            obj.shape_id = to_shape;
            if obj.try_push_inline_slot(value) {
                let expected_slots = obj.slots_ptr_u64();
                debug_assert_eq!(self.fast_objects[idx].slots, expected_slots);
                debug_assert_eq!(self.fast_objects[idx].flags, 0);
                self.fast_objects[idx].shape_id = to_shape;
            } else {
                let slots_ptr = self.push_object_slot_slow(id, value);
                self.fast_objects[idx] = FastObjectView {
                    slots: slots_ptr,
                    shape_id: to_shape,
                    flags: 0,
                };
            }
            true
        } else {
            false
        }
    }

    /// Allocates a dense array from a `Vec<JsValue>`.
    #[inline]
    pub fn alloc_array(&mut self, elements: Vec<JsValue>) -> ArrId {
        self.charge_alloc::<JsArray>(
            elements
                .len()
                .saturating_mul(core::mem::size_of::<JsValue>()),
        );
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

    /// Checks and charges additional dense elements before growing an array.
    #[inline]
    pub fn charge_array_growth(&mut self, count: usize) -> JsResult<()> {
        let bytes = count.saturating_mul(size_of::<JsValue>());
        self.charge_heap(bytes);
        self.charge_gc_growth(bytes);
        self.check_execution()
    }

    /// Resizes the backing storage after the caller has checked array attributes.
    ///
    /// Throws a `RangeError` when `len` exceeds [`MAX_DENSE_ARRAY_LENGTH`].
    #[inline]
    pub fn resize_array_elements(&mut self, id: ArrId, len: usize) -> JsResult<()> {
        if len > MAX_DENSE_ARRAY_LENGTH {
            return Err(crate::error::JsError::range_error(
                "Cannot allocate array storage",
            ));
        }
        self.charge_array_growth(len.saturating_sub(self.get_array(id).elements.len()))?;
        // New slots have no own index property, so they start as holes.
        self.get_array_mut(id).elements.resize(len, JsValue::EMPTY);
        self.sync_array_view(id);
        Ok(())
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

    /// Returns whether `Array.prototype.push` is still the intrinsic function, so
    /// that `array.push(value)` on a plain array cannot run other code.
    ///
    /// A replaced, deleted, or redefined `push` makes the fast paths decline, so
    /// that the call looks the property up like any other method call.
    #[inline(always)]
    pub fn array_push_is_intrinsic(&mut self) -> bool {
        let proto = self.protos.array_proto;
        if let Some(cached) = self.array_push_slot
            && let obj = self.get_object(proto)
            && obj.shape_id == cached.shape_id
            && !obj.has_dict()
        {
            return self.array_push_value_matches(obj.get_slot(cached.slot as usize));
        }
        self.array_push_is_intrinsic_slow()
    }

    #[inline(always)]
    fn array_push_value_matches(&self, value: JsValue) -> bool {
        value.as_native_fn_id().is_some() && value.as_native_fn_id() == self.array_push_fn
    }

    /// Looks `push` up on `Array.prototype` after its shape changed, and caches the
    /// slot when the property is a data property of a shape-mode object.
    #[cold]
    #[inline(never)]
    fn array_push_is_intrinsic_slow(&mut self) -> bool {
        let proto = self.protos.array_proto;
        let key = self.well_known.push;
        let Some((owner, attrs, value)) = self.lookup_prop_in_chain(proto, PropKey::Str(key))
        else {
            return false;
        };
        if owner != proto
            || !matches!(attrs.kind, PropKind::Data { .. })
            || !self.array_push_value_matches(value)
        {
            return false;
        }
        let obj = self.get_object(proto);
        if !obj.has_dict()
            && let Some(slot) = self.shapes.lookup_slot(obj.shape_id, key)
        {
            self.array_push_slot = Some(ArrayPushSlot {
                shape_id: obj.shape_id,
                slot,
            });
        }
        true
    }

    #[inline(always)]
    fn array_push_one_fast_inner<const CHECK_LIMITS: bool>(
        &mut self,
        id: ArrId,
        val: JsValue,
    ) -> Option<usize> {
        if !self.array_push_is_intrinsic() {
            return None;
        }
        let idx = id.index();
        let arr = self.arrays[idx].as_ref().expect("valid ArrId");
        if arr.frozen || !arr.length_writable || arr.extra_props.is_some() {
            return None;
        }
        let arr = self.arrays[idx].as_mut().expect("valid ArrId");
        arr.elements.push(val);
        let len = arr.elements.len();
        self.fast_arrays[idx] = FastArrayView {
            data: arr.elements.as_mut_ptr() as *mut u64,
            len,
        };
        if CHECK_LIMITS {
            self.charge_heap(size_of::<JsValue>());
        } else {
            debug_assert!(self.execution.is_none());
        }
        self.charge_gc_growth(size_of::<JsValue>());
        Some(len)
    }

    /// Fast path for `Array.prototype.push(val)` on a non-frozen dense array.
    ///
    /// Returns the new array length if pushed, or `None` when the array is
    /// frozen so the caller can fall through to the standard `TypeError` path.
    #[inline(always)]
    pub fn array_push_one_fast(&mut self, id: ArrId, val: JsValue) -> Option<usize> {
        self.array_push_one_fast_inner::<true>(id, val)
    }

    /// No-limits AOT fast path for [`Self::array_push_one_fast`].
    #[inline(always)]
    pub fn array_push_one_fast_no_limits(&mut self, id: ArrId, val: JsValue) -> Option<usize> {
        self.array_push_one_fast_inner::<false>(id, val)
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
        self.charge_alloc::<JsClosure>(0);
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
        self.charge_alloc::<UpvalueCell>(0);
        let cell = UpvalueCell { value };
        if let Some(slot) = self.free_upvalues.pop() {
            self.upvalues[slot as usize] = cell;
            self.upvalue_live[slot as usize] = true;
            UpvalueId(slot)
        } else {
            let id = UpvalueId(self.upvalues.len() as u32);
            self.upvalues.push(cell);
            self.upvalue_live.push(true);
            id
        }
    }

    #[inline(always)]
    pub fn get_upvalue(&self, id: UpvalueId) -> JsValue {
        debug_assert!(self.upvalue_live[id.index()], "valid UpvalueId");
        self.upvalues[id.index()].value
    }

    #[inline(always)]
    pub fn set_upvalue(&mut self, id: UpvalueId, value: JsValue) {
        debug_assert!(self.upvalue_live[id.index()], "valid UpvalueId");
        self.upvalues[id.index()].value = value;
    }

    /// Registers a native host function and returns its handle.
    pub fn register_native_fn(&mut self, name: &str, arity: u16, func: NativeFn) -> NativeFnId {
        let name_id = self.intern(name);
        self.register_native_fn_with_id(name_id, arity, func)
    }

    fn register_native_fn_with_id(
        &mut self,
        name: StrId,
        arity: u16,
        func: NativeFn,
    ) -> NativeFnId {
        let id = NativeFnId(self.native_fns.len() as u32);
        self.native_fns.push(NativeFnEntry {
            name,
            func,
            arity,
            name_slot: FnNameSlot::Builtin,
            length_slot: FnNameSlot::Builtin,
            extra_props: None,
            proto_override: None,
            is_constructor: false,
        });
        id
    }

    /// Registers a native function and defines it as a property on `obj`.
    #[inline(never)]
    pub(crate) fn install_method(
        &mut self,
        obj: ObjId,
        name: &str,
        arity: u16,
        func: NativeFn,
    ) -> NativeFnId {
        let key = self.intern(name);
        let id = self.register_native_fn_with_id(key, arity, func);
        self.set_object_prop(obj, key, JsValue::from_native_fn_id(id));
        id
    }

    /// Registers a slice of native methods onto `obj`.
    #[inline(never)]
    pub(crate) fn install_methods(&mut self, obj: ObjId, methods: &[(&str, u16, NativeFn)]) {
        for &(name, arity, func) in methods {
            self.install_method(obj, name, arity, func);
        }
    }

    /// Registers a native function onto the global object.
    #[inline(never)]
    pub(crate) fn register_global_fn(
        &mut self,
        name: &str,
        arity: u16,
        func: NativeFn,
    ) -> NativeFnId {
        let key = self.intern(name);
        let id = self.register_native_fn_with_id(key, arity, func);
        let val = JsValue::from_native_fn_id(id);
        self.set_object_prop(self.global_obj, key, val);
        id
    }

    /// Registers a slice of native functions onto the global object.
    #[inline(never)]
    pub(crate) fn register_global_fns(&mut self, fns: &[(&str, u16, NativeFn)]) {
        for &(name, arity, func) in fns {
            self.register_global_fn(name, arity, func);
        }
    }

    /// Returns the `this` value that ECMA-262 OrdinaryCallBindThis binds for a call of a
    /// non-strict function with `this_val`: `undefined` and `null` become the global object,
    /// and other primitive values become new wrapper objects (ToObject).
    ///
    /// The caller must root a new wrapper object: native code keeps it in the
    /// function's root frame (`sje_rt_coerce_this`).
    #[inline]
    pub fn coerce_sloppy_this(&mut self, this_val: JsValue) -> JsValue {
        if this_val.is_nullish() {
            return JsValue::from_obj_id(self.global_obj);
        }
        if this_val.is_object_like() {
            return this_val;
        }
        match self.primitive_wrapper_proto(this_val) {
            Some(proto) => JsValue::from_obj_id(self.alloc_primitive_wrapper(this_val, proto)),
            None => this_val,
        }
    }

    /// Returns whether `val` is the intrinsic `%eval%` function.
    #[inline]
    pub fn is_intrinsic_eval(&self, val: JsValue) -> bool {
        self.eval_fn.is_some() && val.as_native_fn_id() == self.eval_fn
    }

    #[inline(always)]
    pub fn native_fn(&self, id: NativeFnId) -> NativeFnEntry {
        self.native_fns[id.index()]
    }

    #[inline(always)]
    pub fn native_fn_mut(&mut self, id: NativeFnId) -> &mut NativeFnEntry {
        &mut self.native_fns[id.index()]
    }

    /// Returns the `[[Prototype]]` of the closure or native function `func` when it
    /// is not `%Function.prototype%`. `Some(JsValue::NULL)` is a null prototype.
    /// Returns `None` for the default prototype and for other values.
    #[inline(always)]
    pub fn function_proto_override(&self, func: JsValue) -> Option<JsValue> {
        if let Some(fid) = func.as_func_id() {
            return self.get_closure(fid).proto_override;
        }
        if let Some(nid) = func.as_native_fn_id() {
            return self.native_fns[nid.index()].proto_override;
        }
        None
    }

    /// Select the intrinsic prototype for a function declaration or expression.
    pub fn intrinsic_function_proto(
        &self,
        generator: GeneratorKind,
        is_async: bool,
    ) -> Option<JsValue> {
        let proto = match generator {
            GeneratorKind::Sync => self.protos.generator_function_proto,
            GeneratorKind::Async => self.protos.async_generator_function_proto,
            GeneratorKind::None if is_async => self.protos.async_function_proto,
            GeneratorKind::None => return None,
        };
        Some(JsValue::from_obj_id(proto))
    }

    /// Sets the `[[Prototype]]` of the closure or native function `func` to `proto`,
    /// which must be an object or null. Does nothing for other values.
    pub fn set_function_proto(&mut self, func: JsValue, proto: JsValue) {
        let proto_override =
            (proto != JsValue::from_obj_id(self.protos.function_proto)).then_some(proto);
        if let Some(fid) = func.as_func_id() {
            self.get_closure_mut(fid).proto_override = proto_override;
        } else if let Some(nid) = func.as_native_fn_id() {
            self.native_fns[nid.index()].proto_override = proto_override;
        }
    }

    pub(crate) fn collection_proto_override(&self, extra: Option<ObjId>) -> Option<JsValue> {
        let obj = self.get_object(extra?);
        (obj.flags & OBJ_FLAG_COLLECTION_PROTO != 0).then_some(obj.prototype)
    }

    pub(crate) fn set_collection_proto(&mut self, extra: ObjId, proto: JsValue) {
        self.get_object_mut(extra).flags |= OBJ_FLAG_COLLECTION_PROTO;
        self.set_object_prototype_value(extra, proto);
    }

    /// Returns the `[[Prototype]]` of the object `value` without running Proxy
    /// traps, or `JsValue::NULL` when it has none or `value` is a primitive.
    pub fn ordinary_prototype_of(&self, value: JsValue) -> JsValue {
        if let Some(oid) = value.as_obj_id() {
            return self.get_object(oid).prototype;
        }
        if value.is_callable() {
            return self
                .function_proto_override(value)
                .unwrap_or(JsValue::from_obj_id(self.protos.function_proto));
        }
        let proto = if let Some(id) = value.as_arr_id() {
            return self
                .collection_proto_override(self.get_array(id).extra_props)
                .unwrap_or(JsValue::from_obj_id(self.protos.array_proto));
        } else if let Some(id) = value.as_map_id() {
            return self
                .collection_proto_override(self.get_map(id).extra_props)
                .unwrap_or(JsValue::from_obj_id(self.protos.map_proto));
        } else if let Some(id) = value.as_set_id() {
            return self
                .collection_proto_override(self.get_set(id).extra_props)
                .unwrap_or(JsValue::from_obj_id(self.protos.set_proto));
        } else if value.is_error() {
            self.protos.error_proto
        } else {
            return JsValue::NULL;
        };
        JsValue::from_obj_id(proto)
    }

    /// Allocates an empty `Map`.
    pub fn alloc_map(&mut self) -> MapId {
        self.charge_alloc::<JsMap>(0);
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
        self.charge_alloc::<JsSet>(0);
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
        self.charge_alloc::<JsErrorObj>(0);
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

    /// Allocates a `SuppressedError` object with own `error`, `suppressed`, and `message`.
    pub fn alloc_suppressed_error(
        &mut self,
        error: JsValue,
        suppressed: JsValue,
        message: Option<String>,
    ) -> JsValue {
        let msg = message.unwrap_or_else(|| "An error was suppressed during disposal".to_owned());
        let msg = self.alloc_string(msg);
        let obj = self.alloc_error_object("SuppressedError", Some(msg));
        let k_err = self.intern("error");
        let k_sup = self.intern("suppressed");
        self.define_non_enumerable_prop(obj, k_err, error);
        self.define_non_enumerable_prop(obj, k_sup, suppressed);
        JsValue::from_obj_id(obj)
    }

    /// Returns the prototype of errors that the constructor named `name` creates, for example
    /// `%TypeError.prototype%` for `"TypeError"`. Other names use `%Error.prototype%`.
    pub fn error_proto_for(&self, name: &str) -> ObjId {
        NATIVE_ERROR_NAMES
            .iter()
            .position(|&n| n == name)
            .map_or(self.protos.error_proto, |i| {
                self.protos.native_error_protos[i]
            })
    }

    /// Allocates an error object (`[[ErrorData]]`) whose prototype is the one of the
    /// constructor named `name`, with an own non-enumerable `message` when given.
    pub fn alloc_error_object(&mut self, name: &str, message: Option<StrId>) -> ObjId {
        let obj = self.alloc_object_with_proto(Some(self.error_proto_for(name)));
        self.get_object_mut(obj).is_error = true;
        if let Some(msg) = message {
            let k_msg = self.well_known.message;
            self.define_non_enumerable_prop(obj, k_msg, JsValue::from_str_id(msg));
        }
        obj
    }

    /// Converts a native runtime error into the error object that JavaScript code sees.
    /// The error has an own non-enumerable `stack` string. It is empty because the engine
    /// does not capture stack frames.
    pub fn runtime_error_value(&mut self, kind: &str, message: String) -> JsValue {
        let msg = self.alloc_string(message);
        let obj = self.alloc_error_object(kind, Some(msg));
        let k_stack = self.well_known.stack;
        let empty = JsValue::from_str_id(self.well_known.empty);
        self.define_non_enumerable_prop(obj, k_stack, empty);
        JsValue::from_obj_id(obj)
    }

    /// Defines an own writable, non-enumerable, configurable data property on an object that
    /// no other object uses as a prototype, such as a newly allocated instance.
    pub fn define_non_enumerable_prop(&mut self, obj: ObjId, key: StrId, value: JsValue) {
        let key = PropKey::Str(key);
        self.force_set_own_raw_value(obj, key, value);
        self.get_object_mut(obj).attrs_mut().insert(
            key,
            PropAttrs {
                kind: PropKind::Data { writable: true },
                enumerable: false,
                configurable: true,
            },
        );
        self.sync_object_view(obj);
    }

    /// Defines an own non-writable, non-enumerable, non-configurable data property, such as
    /// a value property of a built-in object like `Math.PI`.
    pub(crate) fn define_constant_prop(&mut self, obj: ObjId, key: StrId, value: JsValue) {
        self.object_define_own_property(
            obj,
            PropKey::Str(key),
            Some(value),
            Some(false),
            None,
            None,
            Some(false),
            Some(false),
        )
        .expect("defining a built-in constant property succeeds");
    }

    /// Allocates a unique `Symbol`.
    pub fn alloc_symbol(&mut self, description: Option<StrId>) -> SymId {
        self.charge_heap(size_of::<JsSymbol>());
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
        self.charge_alloc::<BigInt>(0);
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

    #[inline]
    pub(crate) fn bump_globals_version(&mut self) {
        let next = self.globals_version.wrapping_add(1);
        self.globals_version = if next == 0 { 1 } else { next };
    }

    /// Defines the property `name` of the global object, which makes it a global binding.
    pub fn set_global(&mut self, name: &str, value: JsValue) {
        let key = self.intern(name);
        self.set_object_prop(self.global_obj, key, value);
    }

    /// Returns the value of the global binding `key` without running JavaScript code: a
    /// global lexical binding or a data property of the global object. Returns `None` when
    /// no such binding exists or the lexical binding is not initialized.
    #[inline]
    pub fn get_global(&self, key: StrId) -> Option<JsValue> {
        if let Some(binding) = self.global_lexicals.get(&key) {
            return (binding.value != JsValue::EMPTY).then_some(binding.value);
        }
        let (_, attrs, value) = self.lookup_prop_in_chain(self.global_obj, PropKey::Str(key))?;
        matches!(attrs.kind, PropKind::Data { .. }).then_some(value)
    }

    /// Converts a `JsValue` into a `SameValueZero` collection key for `Map`/`Set`.
    pub fn to_collection_key(&self, val: JsValue) -> CollectionKey {
        if let Some(sid) = val.as_str_id() {
            if let Some(units) = self.unpaired_strings.get(&sid) {
                return CollectionKey::Unpaired(units.clone());
            }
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
            if let Some(value) = self.module_export_value(oid, key) {
                return value.unwrap_or(JsValue::UNDEFINED);
            }
            cur = obj.prototype.as_obj_id();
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
            cur = obj.prototype.as_obj_id();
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
            cur = self.get_object(oid).prototype.as_obj_id();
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

    /// Makes every own property of every live ordinary object non-enumerable.
    ///
    /// The built-ins call this once after installation, before any script runs.
    pub(crate) fn make_all_props_non_enumerable(&mut self) {
        for idx in 0..self.objects.len() {
            let Some(obj) = &self.objects[idx] else {
                continue;
            };
            if obj.has_exotic() || obj.is_frozen() {
                continue;
            }
            let oid = ObjId(idx as u32);
            let keys = self
                .object_own_all_keys(oid)
                .into_iter()
                .map(PropKey::Str)
                .chain(self.object_own_symbols(oid).into_iter().map(PropKey::Sym));
            for key in keys.collect::<Vec<_>>() {
                if self
                    .get_own_prop_attrs(oid, key)
                    .is_some_and(|attrs| attrs.enumerable)
                {
                    self.object_define_own_property(
                        oid,
                        key,
                        None,
                        None,
                        None,
                        None,
                        Some(false),
                        None,
                    )
                    .expect("redefining a built-in property succeeds");
                }
            }
        }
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
        if self.string_wrapper_index(obj_id, key).is_some() {
            return Some(Self::string_index_attrs());
        }
        if let PropKey::Str(s) = key
            && self.is_module_namespace(obj_id)
        {
            return self.module_namespace_attrs(obj_id, s);
        }
        let has = match key {
            PropKey::Str(s) => self.has_own_object_prop(obj_id, s),
            PropKey::Sym(s) => self.has_own_object_symbol_prop(obj_id, s),
        };
        if !has {
            return None;
        }
        let obj = self.get_object(obj_id);
        if let PropKey::Str(s) = key
            && matches!(obj.exotic(), Some(ExoticObject::TypedArray(_)))
            && crate::binary::canonical_numeric_index_string(self.get_str(s)).is_some()
        {
            // An element of a TypedArray is a data property. It is non-writable and
            // non-configurable when the buffer is immutable.
            let mutable = !self.typed_array_is_immutable(obj_id);
            return Some(PropAttrs {
                kind: PropKind::Data { writable: mutable },
                enumerable: true,
                configurable: mutable,
            });
        }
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
    ///
    /// For an index property of a String exotic object, the returned value is
    /// `undefined`; use [`Self::string_wrapper_index_value`] to read it.
    pub fn lookup_prop_in_chain(
        &self,
        obj_id: ObjId,
        key: PropKey,
    ) -> Option<(ObjId, PropAttrs, JsValue)> {
        let mut cur = Some(obj_id);
        while let Some(oid) = cur {
            if self.get_object(oid).has_exotic() && self.is_proxy_obj(oid) {
                // A Proxy has no ordinary properties. Its traps decide.
                return None;
            }
            if self.string_wrapper_index(oid, key).is_some() {
                return Some((oid, Self::string_index_attrs(), JsValue::UNDEFINED));
            }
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
            cur = obj.prototype.as_obj_id();
        }
        None
    }

    /// Writes a raw own data slot on `obj_id` bypassing writability/extensibility
    /// checks (used internally by `Object.defineProperty` and object initialization).
    pub fn force_set_own_raw_value(&mut self, obj_id: ObjId, key: PropKey, value: JsValue) {
        // The parameter of a mapped index of an arguments object holds the value of the
        // property (ECMA-262 10.4.4).
        if self.get_object(obj_id).has_exotic()
            && let Some(cell) = self.mapped_argument_cell(obj_id, key)
        {
            self.set_upvalue(cell, value);
        }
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
                    self.get_object_mut(obj_id).shape_id = new_shape;
                    self.push_object_slot(obj_id, value);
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

    /// Defines or updates an enumerable getter or setter accessor on `obj_id` (used
    /// for object literal `{ get k() {}, set k(v) {} }`).
    pub fn object_define_accessor(
        &mut self,
        obj_id: ObjId,
        key: PropKey,
        func: JsValue,
        is_setter: bool,
    ) {
        self.object_define_accessor_with_enumerable(obj_id, key, func, is_setter, true);
    }

    /// Defines or updates a getter or setter accessor on `obj_id` with the given
    /// `enumerable` attribute. A class `static` accessor uses `enumerable: false`.
    pub(crate) fn object_define_accessor_with_enumerable(
        &mut self,
        obj_id: ObjId,
        key: PropKey,
        func: JsValue,
        is_setter: bool,
        enumerable: bool,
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
            enumerable,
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
            if obj.try_push_inline_slot(value) {
                debug_assert_eq!(self.fast_objects[idx].slots, obj.slots_ptr_u64());
                debug_assert_eq!(self.fast_objects[idx].flags, 0);
                self.fast_objects[idx].shape_id = new_shape;
            } else {
                let slots_ptr = self.push_object_slot_slow(oid, value);
                self.sync_fast_object_view(oid, slots_ptr, new_shape);
            }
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
            if self.is_module_namespace(oid) {
                // `[[DefineOwnProperty]]` of a namespace object rejects a configurable
                // property for every key.
                self.module_namespace_evaluate(invoker, oid, Some(key))?;
                return Err(crate::error::JsError::type_error(
                    "Cannot define property on a module namespace object",
                ));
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
                    // An element of an immutable TypedArray is non-configurable, so
                    // the definition fails.
                    if idx < len && self.typed_array_set_elem(invoker, oid, idx, value)? {
                        return Ok(());
                    }
                }
                return Err(crate::error::JsError::type_error(
                    "Cannot define property on TypedArray",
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
            if let PropKey::Str(s) = key
                && self.is_builtin_fn_prop(target, s)
            {
                self.materialize_builtin_fn_prop(target, s);
            }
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
                && let Some(idx) =
                    crate::proxy_reflect::parse_canonical_array_index(self.get_str(s))
            {
                let arr = self.get_array_mut(aid);
                if idx >= arr.elements.len() && !arr.extensible {
                    return Err(crate::error::JsError::type_error(
                        "Cannot add property, object is not extensible",
                    ));
                }
                let elems = &mut arr.elements;
                if idx >= elems.len() {
                    elems.resize(idx + 1, JsValue::EMPTY);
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

        if let Some(cur_v) = self.string_wrapper_index_value(obj_id, key) {
            // A String index property is non-configurable and non-writable, so only a
            // compatible descriptor with the same value is valid (ECMA-262 10.4.3.2).
            let compatible = configurable != Some(true)
                && enumerable != Some(false)
                && !is_accessor_desc
                && writable != Some(true)
                && value.is_none_or(|v| self.same_value(cur_v, v));
            if compatible {
                return Ok(());
            }
            return Err(crate::error::JsError::type_error(
                "Cannot redefine non-configurable property",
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
            let Some(idx) = crate::binary::valid_integer_index(num, len) else {
                return Ok(false);
            };
            if self.typed_array_is_immutable(obj_id) {
                // The element is a non-configurable, non-writable data property, so
                // `ValidateAndApplyPropertyDescriptor` accepts only a definition that
                // changes nothing. `value` is compared without conversion.
                if configurable == Some(true)
                    || enumerable == Some(false)
                    || is_accessor_desc
                    || writable == Some(true)
                {
                    return Ok(false);
                }
                if let Some(val) = value {
                    let current = self.typed_array_get_elem(obj_id, idx);
                    return Ok(self.same_value(current, val));
                }
                return Ok(true);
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
        if obj.has_exotic()
            && let Some(cell) = self.mapped_argument_cell(obj_id, key)
        {
            return Some(self.get_upvalue(cell));
        }
        match key {
            PropKey::Str(s) => if let Some(dict) = obj.dict() {
                dict.get(&s).copied()
            } else {
                self.shapes
                    .lookup_slot(obj.shape_id, s)
                    .map(|slot| obj.get_slot(slot as usize))
            }
            .or_else(|| self.module_export_value(obj_id, s).flatten()),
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
        arr.extensible = false;
        if let Some(extra) = self.get_array(arr_id).extra_props {
            self.object_freeze(extra);
        }
        self.sync_array_view(arr_id);
    }

    /// Makes `arr_id` non-extensible (`Object.preventExtensions` on an array).
    pub fn array_prevent_extensions(&mut self, arr_id: ArrId) {
        let extra = match self.get_array(arr_id).extra_props {
            Some(extra) => extra,
            None => {
                let extra = self.alloc_object();
                self.get_array_mut(arr_id).extra_props = Some(extra);
                extra
            }
        };
        self.object_prevent_extensions(extra);
        self.get_array_mut(arr_id).extensible = false;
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
        if obj.has_exotic()
            && self
                .string_wrapper_index(obj_id, PropKey::Str(key))
                .is_some()
        {
            return true;
        }
        let has_local = if let Some(dict) = obj.dict() {
            dict.contains_key(&key)
        } else {
            self.shapes.lookup_slot(obj.shape_id, key).is_some()
        };
        if has_local {
            return true;
        }
        self.is_module_export(obj_id, key)
    }

    /// Returns `true` if `obj_id` or any prototype in its chain has `key`.
    pub fn has_object_prop(&self, obj_id: ObjId, key: StrId) -> bool {
        let mut cur = Some(obj_id);
        while let Some(oid) = cur {
            if self.has_own_object_prop(oid, key) {
                return true;
            }
            cur = self.get_object(oid).prototype.as_obj_id();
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
        self.try_set_object_prop_ic(obj_id, key, value, ic);
    }

    /// Writes an own property on `obj_id` using a monomorphic inline cache. Returns
    /// `false` when the write fails: the property is not writable, or it is new and the
    /// object is not extensible.
    #[inline(always)]
    pub fn try_set_object_prop_ic(
        &mut self,
        obj_id: ObjId,
        key: StrId,
        value: JsValue,
        ic: &mut ShapeIc,
    ) -> bool {
        let obj = self.get_object_mut(obj_id);
        if obj.shape_id == ic.shape_id && obj.is_fast_shape() {
            obj.set_slot(ic.slot as usize, value);
            return true;
        }
        self.set_object_prop_slow(obj_id, key, value, Some(ic))
    }

    /// Writes an own property on `obj_id`, transitioning its hidden class if needed.
    #[inline]
    pub fn set_object_prop(&mut self, obj_id: ObjId, key: StrId, value: JsValue) {
        self.set_object_prop_slow(obj_id, key, value, None);
    }

    /// Writes an own property on `obj_id` like [`Self::set_object_prop`]. Returns `false`
    /// when the write fails: the property is not writable, or it is new and the object is
    /// not extensible.
    #[inline]
    pub fn try_set_object_prop(&mut self, obj_id: ObjId, key: StrId, value: JsValue) -> bool {
        self.set_object_prop_slow(obj_id, key, value, None)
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
            let idx = obj_id.index();
            let obj = self.objects[idx].as_mut().expect("valid ObjId");
            debug_assert!(obj.is_fast_shape());
            obj.shape_id = new_shape;
            if obj.try_push_inline_slot(value) {
                debug_assert_eq!(self.fast_objects[idx].slots, obj.slots_ptr_u64());
                debug_assert_eq!(self.fast_objects[idx].flags, 0);
                self.fast_objects[idx].shape_id = new_shape;
            } else {
                let slots_ptr = self.push_object_slot_slow(obj_id, value);
                self.sync_fast_object_view(obj_id, slots_ptr, new_shape);
            }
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
    ) -> bool {
        let obj = self.get_object(obj_id);
        if obj.is_fast_shape() {
            let shape_id = obj.shape_id;
            if let Some(slot) = self.shapes.lookup_slot(shape_id, key) {
                self.get_object_mut(obj_id).set_slot(slot as usize, value);
                if let Some(cache) = ic {
                    cache.shape_id = shape_id;
                    cache.slot = slot;
                }
                return true;
            }
            self.set_fast_shape_new_prop(obj_id, shape_id, key, value, ic);
            return true;
        }
        if obj.is_frozen() {
            return false;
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
            return false;
        }
        if exists
            && let Some(attrs) = obj.attrs().and_then(|a| a.get(&PropKey::Str(key)))
            && !matches!(attrs.kind, PropKind::Data { writable: true })
        {
            return false;
        }

        if is_dict {
            let rare = self.get_object_mut(obj_id).rare_mut();
            let dict = rare.dict.as_mut().unwrap();
            let inserted = dict.insert(key, value).is_none();
            if inserted && let Some(order) = &mut rare.dict_order {
                order.push(key);
            }
            return true;
        }

        if let Some(slot) = existing_slot {
            self.get_object_mut(obj_id).set_slot(slot as usize, value);
            return true;
        }

        if let Some((new_shape, _)) = self.shapes.transition(shape_id, key) {
            self.get_object_mut(obj_id).shape_id = new_shape;
            self.push_object_slot(obj_id, value);
            self.sync_object_view(obj_id);
            return true;
        }

        self.convert_object_to_dict(obj_id);
        let rare = self.get_object_mut(obj_id).rare_mut();
        rare.dict.as_mut().unwrap().insert(key, value);
        rare.dict_order.as_mut().unwrap().push(key);
        true
    }

    /// Deletes an own property on `obj_id`, converting to dictionary mode if needed.
    pub fn delete_object_prop(&mut self, obj_id: ObjId, key: StrId) -> bool {
        if !self.has_own_object_prop(obj_id, key) {
            return true;
        }
        if self.is_module_namespace(obj_id) {
            // An export of a module namespace object is not configurable.
            return false;
        }
        if self
            .string_wrapper_index(obj_id, PropKey::Str(key))
            .is_some()
        {
            return false;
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
            {
                rare.forget_dict_key(key);
            }
            if let Some(attrs) = &mut rare.attrs {
                attrs.remove(&PropKey::Str(key));
            }
        }
        if self.get_object(obj_id).has_exotic() {
            self.unmap_argument(obj_id, PropKey::Str(key));
        }
        self.bump_proto_set_version();
        true
    }

    pub(crate) fn convert_object_to_dict(&mut self, obj_id: ObjId) {
        let shape_id = self.get_object(obj_id).shape_id;
        let keys = self.shapes.get(shape_id).keys.clone();
        let obj = self.get_object_mut(obj_id);
        let mut dict = FxHashMap::with_capacity_and_hasher(keys.len() + 4, Default::default());
        for (&k, &v) in keys.iter().zip(obj.slots().iter()) {
            dict.insert(k, v);
        }
        let freed_block = obj.clear_slots_for_dict();
        obj.set_dict(dict, keys);
        if freed_block != NO_INLINE_BLOCK {
            self.slot_pool.free_block(freed_block);
        }
        self.sync_object_view(obj_id);
    }

    /// Returns all own string keys of `obj_id` (enumerable and non-enumerable) in the
    /// order of ECMA-262 `OrdinaryOwnPropertyKeys`: array index keys in ascending
    /// order, then the other keys in insertion order.
    pub fn object_own_all_keys(&self, obj_id: ObjId) -> Vec<StrId> {
        let obj = self.get_object(obj_id);
        if matches!(obj.exotic(), Some(ExoticObject::ModuleNamespace(_))) {
            return self.module_export_names(obj_id).to_vec();
        }
        if let Some(order) = obj.rare().and_then(ObjectRareData::dict_keys_in_order) {
            let mut keys = order.into_owned();
            self.sort_index_keys_first(&mut keys);
            return keys;
        }
        let mut keys = self.shapes.get(obj.shape_id).keys.clone();
        let is_index =
            |k: StrId| crate::proxy_reflect::parse_canonical_array_index(self.get_str(k)).is_some();
        if self.shapes.has_index_key(obj.shape_id, is_index) {
            self.sort_index_keys_first(&mut keys);
        }
        keys
    }

    /// Returns own enumerable string keys of `obj_id` in the order of
    /// [`Heap::object_own_all_keys`].
    pub fn object_own_keys(&self, obj_id: ObjId) -> Vec<StrId> {
        let all = self.object_own_all_keys(obj_id);
        if self.is_deferred_module_namespace(obj_id) {
            // A deferred namespace lists the export `then` as a key, but has no property
            // for it.
            return all
                .into_iter()
                .filter(|&k| self.is_module_export(obj_id, k))
                .collect();
        }
        let Some(attrs) = self.get_object(obj_id).attrs() else {
            return all;
        };
        all.into_iter()
            .filter(|&k| attrs.get(&PropKey::Str(k)).is_none_or(|a| a.enumerable))
            .collect()
    }

    /// Returns all own string keys of `obj_id` (enumerable and non-enumerable),
    /// prepending integer indices `"0"..len` for `TypedArray` and `String` objects.
    pub fn object_own_all_keys_mut(&mut self, obj_id: ObjId) -> Vec<StrId> {
        if self.string_wrapper_data(obj_id).is_some() {
            let ordinary = self.object_own_all_keys(obj_id);
            return self.string_wrapper_own_keys(obj_id, ordinary);
        }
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
    /// indices `"0"..len` for `TypedArray` and `String` objects.
    pub fn object_own_keys_mut(&mut self, obj_id: ObjId) -> Vec<StrId> {
        if self.string_wrapper_data(obj_id).is_some() {
            let ordinary = self.object_own_keys(obj_id);
            return self.string_wrapper_own_keys(obj_id, ordinary);
        }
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
        if let Some(mid) = target.as_map_id() {
            if let Some(extra) = self.get_map(mid).extra_props {
                return Some(extra);
            }
            if create {
                let id = self.alloc_object();
                self.get_map_mut(mid).extra_props = Some(id);
                return Some(id);
            }
            return None;
        }
        if let Some(sid) = target.as_set_id() {
            if let Some(extra) = self.get_set(sid).extra_props {
                return Some(extra);
            }
            if create {
                let id = self.alloc_object();
                self.get_set_mut(sid).extra_props = Some(id);
                return Some(id);
            }
            return None;
        }
        if let Some(nid) = target.as_native_fn_id() {
            if let Some(extra) = self.native_fn(nid).extra_props {
                return Some(extra);
            }
            if create {
                let id = self.alloc_object();
                self.native_fn_mut(nid).extra_props = Some(id);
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

    /// Whether a private element can be added to `target` (ECMA-262 PrivateFieldAdd and
    /// PrivateMethodOrAccessorAdd: the object must be extensible). A Proxy counts as
    /// extensible, so that this check never runs user code.
    fn can_add_private_element(&self, target: JsValue) -> bool {
        if let Some(oid) = target.as_obj_id() {
            let obj = self.get_object(oid);
            return matches!(obj.exotic(), Some(ExoticObject::Proxy(_))) || obj.is_extensible();
        }
        if let Some(aid) = target.as_arr_id() {
            return self.get_array(aid).extensible;
        }
        if let Some(fid) = target.as_func_id() {
            return self
                .get_closure(fid)
                .extra_props
                .is_none_or(|extra| self.get_object(extra).is_extensible());
        }
        if let Some(mid) = target.as_map_id() {
            return self
                .get_map(mid)
                .extra_props
                .is_none_or(|extra| self.get_object(extra).is_extensible());
        }
        if let Some(sid) = target.as_set_id() {
            return self
                .get_set(sid)
                .extra_props
                .is_none_or(|extra| self.get_object(extra).is_extensible());
        }
        if let Some(nid) = target.as_native_fn_id() {
            return self
                .native_fn(nid)
                .extra_props
                .is_none_or(|extra| self.get_object(extra).is_extensible());
        }
        true
    }

    /// Defines a private field or method on `target`.
    pub fn define_private_slot(
        &mut self,
        target: JsValue,
        slot_id: u64,
        slot: PrivateSlot,
    ) -> JsResult<()> {
        let can_add = self.can_add_private_element(target);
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
        if !can_add {
            return Err(crate::error::JsError::type_error(
                "Cannot define private member on non-extensible object",
            ));
        }
        map.insert(slot_id, slot);
        Ok(())
    }

    /// Defines a private getter or setter on `target`, merging it with the other half of
    /// the same accessor when that half is already defined.
    ///
    /// Throws a `TypeError` when `target` already has this half, for example when the
    /// constructor runs twice on the same object through a return override.
    pub fn define_private_accessor(
        &mut self,
        target: JsValue,
        slot_id: u64,
        func: JsValue,
        is_setter: bool,
    ) -> JsResult<()> {
        let can_add = self.can_add_private_element(target);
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
            None if !can_add => {
                return Err(crate::error::JsError::type_error(
                    "Cannot define private member on non-extensible object",
                ));
            }
            None => (JsValue::UNDEFINED, JsValue::UNDEFINED),
            Some(PrivateSlot::Accessor { get, set })
                if !(if is_setter { set } else { get }).is_callable() =>
            {
                (get, set)
            }
            Some(_) => {
                return Err(crate::error::JsError::type_error(
                    "Cannot declare same private member twice",
                ));
            }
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
        self.alloc_exotic_object_with_proto_value(
            proto.map_or(JsValue::NULL, JsValue::from_obj_id),
            exotic,
        )
    }

    /// Allocates an exotic object whose `[[Prototype]]` is `proto`: `null` or an object-like
    /// value, including an array, `Map`, `Set`, or function.
    pub fn alloc_exotic_object_with_proto_value(
        &mut self,
        proto: JsValue,
        exotic: ExoticObject,
    ) -> ObjId {
        let id = self.alloc_object_with_proto_value(proto);
        self.get_object_mut(id).set_exotic(exotic);
        self.sync_object_view(id);
        self.bump_proto_set_version();
        id
    }

    /// Returns `true` if `val` can be invoked as a function (JS closure, native function,
    /// exotic callable such as `PromiseResolver`/`BoundNative`, or built-in function object
    /// with native call slots).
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
            return self.native_call_slots(oid).is_some();
        }
        false
    }

    /// Returns `true` if `val` can be invoked as a constructor (`new` / `Reflect.construct`).
    pub fn is_constructor_val(&self, val: JsValue) -> bool {
        if let Some(fid) = val.as_func_id() {
            return self.get_closure(fid).is_constructor;
        }
        if let Some(nid) = val.as_native_fn_id() {
            return self.native_fn(nid).is_constructor;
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
            return self
                .native_call_slots(oid)
                .is_some_and(|slots| slots.is_constructor);
        }
        false
    }

    /// Returns the value of the own data property `key` of the prototype object
    /// `proto`, or `None` when `key` is not an own data property in a slot of `proto`.
    ///
    /// The result is cached until the shape of `proto` or [`Self::proto_set_version`]
    /// changes, so a built-in method on a prototype is found without a property
    /// lookup, and a user override of the method is still observed.
    #[inline]
    pub(crate) fn proto_own_data_prop(&mut self, proto: ObjId, key: StrId) -> Option<JsValue> {
        let index = proto_slot_cache_index(proto, key);
        let entry = self.proto_slot_cache[index];
        let obj = self.get_object(proto);
        if entry.version == self.proto_set_version
            && entry.proto == proto
            && entry.key == key
            && entry.shape_id == obj.shape_id
            && !obj.has_dict()
        {
            return Some(obj.get_slot(entry.slot as usize));
        }
        self.fill_proto_slot_cache(proto, key, index)
    }

    #[cold]
    #[inline(never)]
    fn fill_proto_slot_cache(&mut self, proto: ObjId, key: StrId, index: usize) -> Option<JsValue> {
        let obj = self.get_object(proto);
        if obj.has_dict() {
            return None;
        }
        let slot = self.shapes.lookup_slot(obj.shape_id, key)?;
        if obj
            .attrs()
            .and_then(|attrs| attrs.get(&PropKey::Str(key)))
            .is_some_and(|attrs| matches!(attrs.kind, PropKind::Accessor { .. }))
        {
            return None;
        }
        let value = obj.get_slot(slot as usize);
        self.proto_slot_cache[index] = ProtoSlotCache {
            version: self.proto_set_version,
            proto,
            key,
            shape_id: obj.shape_id,
            slot,
        };
        Some(value)
    }

    /// Returns the lazily initialized `.prototype` object of a JS closure.
    #[inline]
    pub fn closure_prototype(&mut self, func_id: FuncId) -> ObjId {
        if let Some(proto) = self.get_closure(func_id).prototype {
            return proto;
        }
        self.init_closure_prototype(func_id)
    }

    /// Returns the `[[Prototype]]` of an object that `new` creates with the closure
    /// `func_id` as `new.target`: the value of its `prototype` property when that is an
    /// Object, else `%Object.prototype%` (ECMA-262 GetPrototypeFromConstructor).
    pub fn closure_instance_prototype(&mut self, func_id: FuncId) -> JsValue {
        if let Some(value) = self.get_closure(func_id).prototype_value
            && value.is_object_like()
        {
            return value;
        }
        JsValue::from_obj_id(self.closure_prototype(func_id))
    }

    /// Returns the value of the `prototype` own property of a JS closure.
    pub(crate) fn closure_prototype_value(&mut self, func_id: FuncId) -> JsValue {
        if let Some(value) = self.get_closure(func_id).prototype_value {
            return value;
        }
        JsValue::from_obj_id(self.closure_prototype(func_id))
    }

    /// Stores `value` in the `prototype` own property of a JS closure.
    pub(crate) fn set_closure_prototype_value(&mut self, func_id: FuncId, value: JsValue) {
        let object_proto = self.protos.object_proto;
        let closure = self.get_closure_mut(func_id);
        if let Some(proto) = value.as_obj_id() {
            closure.prototype = Some(proto);
            closure.prototype_value = None;
        } else {
            // `prototype` holds `%Object.prototype%` for a value that is not an ordinary
            // object. `new` reads the value through `closure_instance_prototype`, which
            // keeps an array, `Map`, `Set`, or function and ignores a primitive.
            closure.prototype = Some(object_proto);
            closure.prototype_value = Some(value);
            if value.is_object_like() {
                // `new` now uses an array, `Map`, `Set`, or function as the prototype,
                // which caches that expect `closure.prototype` do not see.
                self.bump_proto_set_version();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn init_closure_prototype(&mut self, func_id: FuncId) -> ObjId {
        // The `prototype` of a generator function inherits from %GeneratorPrototype% or
        // %AsyncGeneratorPrototype% and has no `constructor` property.
        let proto = match self.get_closure(func_id).generator {
            GeneratorKind::Sync => self.alloc_object_with_proto(Some(self.protos.generator_proto)),
            GeneratorKind::Async => {
                self.alloc_object_with_proto(Some(self.protos.async_generator_proto))
            }
            GeneratorKind::None => {
                let proto = self.alloc_object();
                // ECMA-262 10.2.5 MakeConstructor: `constructor` is not enumerable.
                self.define_non_enumerable_prop(
                    proto,
                    self.well_known.constructor,
                    JsValue::from_func_id(func_id),
                );
                proto
            }
        };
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
    #[cold]
    pub fn collect_garbage_with_upvalues(
        &mut self,
        roots: &[JsValue],
        root_upvalues: &[UpvalueId],
    ) -> usize {
        let mut marked = GcMarkSets::default();

        let mut worklist: Vec<JsValue> = Vec::with_capacity(
            roots.len()
                + self.temp_roots.len()
                + root_upvalues.len()
                + self.global_lexicals.len()
                + 20,
        );
        worklist.extend_from_slice(roots);
        worklist.extend_from_slice(&self.temp_roots);
        self.host_roots.retain(|root| {
            if let Some(value) = root.upgrade() {
                worklist.push(*value);
                true
            } else {
                false
            }
        });
        for &uid in root_upvalues {
            if marked.upvals.insert(uid.0) && self.upvalue_live[uid.index()] {
                worklist.push(self.upvalues[uid.index()].value);
            }
        }
        worklist.extend(self.global_lexicals.values().map(|binding| binding.value));
        for sym in &self.symbols {
            if let Some(desc) = sym.description
                && self.strings[desc.index()]
                    .as_ref()
                    .is_some_and(|s| !s.is_interned() || s.is_weak_interned())
            {
                marked.strs.insert(desc.0);
            }
        }
        worklist.extend_from_slice(&self.active_array_joins);
        for nf in &self.native_fns {
            if let Some(extra) = nf.extra_props {
                worklist.push(JsValue::from_obj_id(extra));
            }
            if let Some(proto) = nf.proto_override {
                worklist.push(proto);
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
        worklist.push(JsValue::from_obj_id(self.protos.async_function_proto));
        worklist.push(JsValue::from_obj_id(self.protos.generator_function_proto));
        worklist.push(JsValue::from_obj_id(
            self.protos.async_generator_function_proto,
        ));
        worklist.push(JsValue::from_obj_id(self.protos.map_proto));
        worklist.push(JsValue::from_obj_id(self.protos.set_proto));
        worklist.push(JsValue::from_obj_id(self.protos.error_proto));
        worklist.push(JsValue::from_obj_id(self.protos.iterator_proto));
        for p in self.protos.iterator_kind_protos.all() {
            worklist.push(JsValue::from_obj_id(p));
        }
        worklist.push(JsValue::from_obj_id(self.protos.async_iterator_proto));
        worklist.push(JsValue::from_obj_id(self.protos.generator_proto));
        worklist.push(JsValue::from_obj_id(self.protos.async_generator_proto));
        worklist.push(JsValue::from_obj_id(
            self.protos.async_from_sync_iterator_proto,
        ));
        worklist.push(JsValue::from_obj_id(self.protos.promise_proto));
        worklist.push(JsValue::from_obj_id(self.protos.regexp_proto));
        worklist.extend(self.regexp_pristine.gc_roots());
        worklist.push(JsValue::from_obj_id(self.protos.weak_map_proto));
        worklist.push(JsValue::from_obj_id(self.protos.weak_set_proto));
        worklist.push(JsValue::from_obj_id(self.protos.weak_ref_proto));
        worklist.push(JsValue::from_obj_id(
            self.protos.finalization_registry_proto,
        ));
        worklist.push(JsValue::from_obj_id(self.protos.disposable_stack_proto));
        worklist.push(JsValue::from_obj_id(
            self.protos.async_disposable_stack_proto,
        ));
        worklist.push(JsValue::from_obj_id(self.protos.array_buffer_proto));
        worklist.push(JsValue::from_obj_id(self.protos.shared_array_buffer_proto));
        worklist.push(JsValue::from_obj_id(self.protos.data_view_proto));
        worklist.push(JsValue::from_obj_id(self.protos.typed_array_base_proto));
        for p in self.protos.typed_array_protos {
            worklist.push(JsValue::from_obj_id(p));
        }
        worklist.push(JsValue::from_obj_id(self.protos.date_proto));
        for p in self.protos.temporal_protos {
            worklist.push(JsValue::from_obj_id(p));
        }
        for p in self.protos.native_error_protos {
            worklist.push(JsValue::from_obj_id(p));
        }
        for oid in [
            self.array_buffer_ctor,
            self.shared_array_buffer_ctor,
            self.data_view_ctor,
        ]
        .into_iter()
        .chain(self.typed_array_ctors)
        .flatten()
        {
            worklist.push(JsValue::from_obj_id(oid));
        }
        for oid in [self.object_ctor, self.iterator_ctor, self.promise_ctor]
            .into_iter()
            .flatten()
        {
            worklist.push(JsValue::from_obj_id(oid));
        }
        if let Some(oid) = self.array_ctor {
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

        if let Some(ids) = &self.unhandled_rejections {
            worklist.extend(ids.iter().copied().map(JsValue::from_obj_id));
        }

        for mt in &self.microtasks {
            mt.for_each_value(|v| worklist.push(v));
        }
        for import in &self.dynamic_imports {
            worklist.push(JsValue::from_obj_id(import.promise));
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
                        if !obj.prototype.is_null() {
                            worklist.push(obj.prototype);
                        }
                        worklist.extend(obj.slots().iter().copied());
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
                                                && self.upvalue_live[uv.index()]
                                            {
                                                worklist.push(self.upvalues[uv.index()].value);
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
                                            r.for_each_value(|v| worklist.push(v));
                                        }
                                    }
                                    ExoticObject::ArrayIterator { target, .. } => {
                                        worklist.push(*target);
                                    }
                                    ExoticObject::StringIterator { target, .. } => {
                                        marked.strs.insert(target.0);
                                    }
                                    ExoticObject::RegExpStringIterator(state) => {
                                        worklist.push(state.matcher);
                                        marked.strs.insert(state.string.0);
                                    }
                                    ExoticObject::MapIterator { target, .. } => {
                                        worklist.push(JsValue::from_map_id(*target));
                                    }
                                    ExoticObject::SetIterator { target, .. } => {
                                        worklist.push(JsValue::from_set_id(*target));
                                    }
                                    ExoticObject::IteratorHelper(h) => {
                                        h.trace(&mut worklist);
                                    }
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
                                    ExoticObject::AsyncFromSyncIterator {
                                        iterator,
                                        next_method,
                                    } => {
                                        worklist.push(*iterator);
                                        worklist.push(*next_method);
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
                                    ExoticObject::DisposableStack(ds) => {
                                        for r in &ds.resources {
                                            worklist.push(r.value);
                                            worklist.push(r.method);
                                            worklist.extend(r.arg);
                                        }
                                    }
                                    ExoticObject::ArrayBuffer(_) => {}
                                    ExoticObject::DataView(dv) => {
                                        worklist.push(JsValue::from_obj_id(dv.buffer));
                                    }
                                    ExoticObject::TypedArray(ta) => {
                                        worklist.push(JsValue::from_obj_id(ta.buffer));
                                    }
                                    ExoticObject::Date(_)
                                    | ExoticObject::Temporal(_)
                                    | ExoticObject::RawJson => {}
                                    ExoticObject::MappedArguments(state) => {
                                        for &uv in state.cells.iter().flatten() {
                                            if marked.upvals.insert(uv.0)
                                                && self.upvalue_live[uv.index()]
                                            {
                                                worklist.push(self.upvalues[uv.index()].value);
                                            }
                                        }
                                    }
                                    ExoticObject::PrimitiveWrapper(prim) => {
                                        worklist.push(*prim);
                                    }
                                    ExoticObject::ModuleNamespace(ns) => {
                                        ns.for_each_value(|v| worklist.push(v));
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
                        if let Some(proto) = cl.prototype_value {
                            worklist.push(proto);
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
                        if let Some(proto) = cl.proto_override {
                            worklist.push(proto);
                        }
                        if let Some(fi) = cl.field_init {
                            worklist.push(fi);
                        }
                        if let Some(me) = cl.module_exports {
                            worklist.push(JsValue::from_obj_id(me));
                        }
                        for &uid in &cl.upvalues {
                            if marked.upvals.insert(uid.0) && self.upvalue_live[uid.index()] {
                                worklist.push(self.upvalues[uid.index()].value);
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
                self.enqueue_microtask(Microtask::Invoke {
                    callee: cb,
                    this_val: JsValue::UNDEFINED,
                    args: vec![held],
                });
            }
        }

        let mut freed = 0usize;

        let sweep_weak =
            self.weak_intern_sweep && (self.weak_interned > 0 || self.shapes.has_collectible());
        let mut used_shapes: Vec<u32> = Vec::new();
        let mut seen_shapes = IdSet::default();
        for (i, slot) in self.objects.iter_mut().enumerate() {
            if slot.is_some() && !marked.objs.contains(&(i as u32)) {
                if let Some(obj) = slot.take()
                    && obj.inline_block != NO_INLINE_BLOCK
                {
                    self.slot_pool.free_block(obj.inline_block);
                }
                self.fast_objects[i] = FastObjectView::default();
                self.free_objects.push(i as u32);
                freed += 1;
            } else if sweep_weak
                && let Some(obj) = slot
                && seen_shapes.insert(obj.shape_id)
            {
                used_shapes.push(obj.shape_id);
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
        for (i, live) in self.upvalue_live.iter_mut().enumerate() {
            if *live && !marked.upvals.contains(&(i as u32)) {
                *live = false;
                self.upvalues[i].value = JsValue::UNDEFINED;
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
        if sweep_weak {
            // A live shape keeps its keys alive; a shape that no live object uses is freed.
            let strs = &mut marked.strs;
            self.shapes.collect(&used_shapes, |key| {
                strs.insert(key.0);
            });
        }
        self.string_arena.flush_current();
        let mut had_arena_frees = false;
        for (i, slot) in self.strings.iter_mut().enumerate() {
            if let Some(s) = slot
                && (!s.is_interned() || (sweep_weak && s.is_weak_interned()))
                && !marked.strs.contains(&(i as u32))
            {
                if s.is_interned() {
                    self.intern_map.remove(s.as_str());
                    self.weak_interned -= 1;
                    self.shapes.clear_weak_key(StrId(i as u32));
                }
                if s.is_arena() {
                    self.string_arena
                        .release_string_flushed(s.chunk_id(), s.len());
                    had_arena_frees = true;
                } else if s.is_shared() {
                    self.shared_strings.release(s.shared_id());
                }
                *slot = None;
                if !self.unpaired_strings.is_empty() {
                    self.unpaired_strings.remove(&StrId(i as u32));
                }
                self.free_strings.push(i as u32);
                freed += 1;
            }
        }
        if had_arena_frees || self.string_arena.has_pending_releases {
            self.string_arena.reclaim_and_compact(&mut self.strings);
        }
        self.regexp_input_cache.invalidate_dead(&self.strings);
        self.utf16_index.retain_live(&self.strings);
        for (i, slot) in self.bigints.iter_mut().enumerate() {
            if slot.is_some() && !marked.bigints.contains(&(i as u32)) {
                *slot = None;
                self.free_bigints.push(i as u32);
                freed += 1;
            }
        }

        self.alloc_since_gc = 0;
        self.gc_growth_bytes = 0;
        self.gc_threshold = self.gc_threshold_base.saturating_add(
            self.live_gc_units(&marked)
                .saturating_sub(GC_PACING_FREE_UNITS),
        );
        self.gc_collections += 1;
        self.bump_proto_set_version();
        freed
    }

    /// Estimates the size of the surviving heap in the units that allocation
    /// charges: one per live cell plus one per [`GC_BYTES_PER_UNIT`] bytes of
    /// variable-size data.
    fn live_gc_units(&self, marked: &GcMarkSets) -> usize {
        let cells = marked.objs.len()
            + marked.arrs.len()
            + marked.funcs.len()
            + marked.upvals.len()
            + marked.maps.len()
            + marked.sets.len()
            + marked.errs.len()
            + marked.strs.len()
            + marked.bigints.len();
        let mut bytes = 0usize;
        for i in marked.arrs.iter() {
            if let Some(arr) = &self.arrays[i as usize] {
                bytes += arr.elements.len() * size_of::<JsValue>();
            }
        }
        for i in marked.maps.iter() {
            if let Some(map) = &self.maps[i as usize] {
                bytes += map.entries.len()
                    * (size_of::<Option<(JsValue, JsValue)>>()
                        + size_of::<(CollectionKey, usize)>());
            }
        }
        for i in marked.sets.iter() {
            if let Some(set) = &self.sets[i as usize] {
                bytes += set.entries.len()
                    * (size_of::<Option<JsValue>>() + size_of::<(CollectionKey, usize)>());
            }
        }
        for i in marked.strs.iter() {
            if let Some(Some(s)) = self.strings.get(i as usize) {
                bytes += s.len();
            }
        }
        cells.saturating_add(bytes / GC_BYTES_PER_UNIT)
    }
}

/// A set of slot indices stored as a bit vector, sized by the largest index.
#[derive(Default)]
struct IdSet {
    words: Vec<u64>,
    len: usize,
}

impl IdSet {
    /// Adds `id`; returns `false` if it was already present.
    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let word = (id >> 6) as usize;
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        let bit = 1u64 << (id & 63);
        let present = self.words[word] & bit != 0;
        self.words[word] |= bit;
        self.len += usize::from(!present);
        !present
    }

    #[inline]
    fn contains(&self, id: &u32) -> bool {
        self.words
            .get((*id >> 6) as usize)
            .is_some_and(|word| word & (1u64 << (*id & 63)) != 0)
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(i, &word)| {
            let mut rest = word;
            core::iter::from_fn(move || {
                if rest == 0 {
                    return None;
                }
                let bit = rest.trailing_zeros();
                rest &= rest - 1;
                Some((i as u32) << 6 | bit)
            })
        })
    }
}

#[derive(Default)]
struct GcMarkSets {
    objs: IdSet,
    arrs: IdSet,
    funcs: IdSet,
    upvals: IdSet,
    maps: IdSet,
    sets: IdSet,
    errs: IdSet,
    strs: IdSet,
    bigints: IdSet,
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
