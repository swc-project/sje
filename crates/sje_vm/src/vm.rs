//! Register-based bytecode VM with flat register stack and monomorphic inline caches.

use std::{
    cell::Cell,
    collections::{HashMap, VecDeque},
    hint::cold_path,
    ops::Range,
};

use sje_compiler::{
    CompiledModule, ConstValue, DECORATOR_FLAG_STATIC, DECORATOR_KIND_ACCESSOR,
    DECORATOR_KIND_FIELD, DECORATOR_KIND_GETTER, DECORATOR_KIND_METHOD, DECORATOR_KIND_SETTER,
    DirectEvalContext, FN_NAME_PREFIX_GET, FN_NAME_PREFIX_SET, FunctionProto, GlobalDeclarations,
    Instr, METHOD_KIND_GET, METHOD_KIND_SET, compile_direct_eval_source, compile_module_source,
    compile_source,
};
use sje_runtime::{
    AsyncGenRequest, DynamicImport, ExoticObject, FnNameSlot, GeneratorResumeKind, GeneratorState,
    GeneratorStatus, GlobalDeclarationNames, Heap, IC_UNINITIALIZED, JsClosure, JsError, JsInvoker,
    JsObject, JsResult, MethodKind, ModuleBinding, NativeFn, PrivateSlot, PromiseReaction, PropKey,
    PropKind, ShapeIc, UpvalueId,
    arguments::ArgumentsCallee,
    decorators::DecoratorKind,
    from_usize_len,
    promise_iter::{error_to_js_value, invoke_promise_resolver, make_iter_result},
};
use sje_value::{FuncId, JsValue, NativeFnId, ObjId, StrId};
use smallvec::SmallVec;

use crate::module_record::{ExportTarget, ModuleLinkRecord, ModuleRecords, SourceRecord};
use crate::packed::{
    OP_ADD, OP_ADD_INT_IMM, OP_ADD_LE_BACK, OP_ADD_UPVAL_INT_IMM, OP_ARRAY_PUSH, OP_BIT_AND,
    OP_BIT_NOT, OP_BIT_OR, OP_BIT_OR_INT_IMM, OP_BIT_XOR, OP_CALL, OP_CALL_KNOWN, OP_CALL_METHOD,
    OP_CALL_PUSH_1, OP_CALL_SELF, OP_CHECK_TDZ, OP_COERCE_THIS, OP_CONSTRUCT, OP_DEC,
    OP_DEFINE_OWN_PROP, OP_DIV, OP_EQ, OP_FOR_IN_HAS, OP_GE, OP_GE_JUMP_FALSE_BACK,
    OP_GE_JUMP_FALSE_FWD, OP_GET_ELEM, OP_GET_GLOBAL, OP_GET_LENGTH, OP_GET_LOCAL_CELL,
    OP_GET_PROP, OP_GET_UPVAL, OP_GT, OP_GT_INT_IMM_JUMP_FALSE_BACK, OP_GT_INT_IMM_JUMP_FALSE_FWD,
    OP_GT_JUMP_FALSE_BACK, OP_GT_JUMP_FALSE_FWD, OP_INC, OP_INC_LE_BACK, OP_INC_LT_BACK,
    OP_INC_LT_INT_IMM_BACK, OP_JUMP_BACK, OP_JUMP_FWD, OP_JUMP_IF_FALSE_BACK, OP_JUMP_IF_FALSE_FWD,
    OP_JUMP_IF_NOT_NULLISH_BACK, OP_JUMP_IF_NOT_NULLISH_FWD, OP_JUMP_IF_NULLISH_BACK,
    OP_JUMP_IF_NULLISH_FWD, OP_JUMP_IF_TRUE_BACK, OP_JUMP_IF_TRUE_FWD, OP_LE,
    OP_LE_JUMP_FALSE_BACK, OP_LE_JUMP_FALSE_FWD, OP_LOAD_CONST, OP_LOAD_EMPTY, OP_LOAD_FALSE,
    OP_LOAD_INT, OP_LOAD_NULL, OP_LOAD_THIS, OP_LOAD_TRUE, OP_LOAD_UNDEF, OP_LT,
    OP_LT_INT_IMM_JUMP_FALSE_BACK, OP_LT_INT_IMM_JUMP_FALSE_FWD, OP_LT_JUMP_FALSE_BACK,
    OP_LT_JUMP_FALSE_FWD, OP_MOVE, OP_MUL, OP_MUL_INT_IMM, OP_NE, OP_NEG, OP_NEW_ARRAY,
    OP_NEW_OBJECT, OP_NOP, OP_NOT, OP_REM, OP_REM_INT_IMM, OP_RETURN, OP_SET_ELEM, OP_SET_GLOBAL,
    OP_SET_LOCAL_CELL, OP_SET_PROP, OP_SET_UPVAL, OP_SHL, OP_SHR, OP_SHR_INT_IMM, OP_SLOW,
    OP_STRICT_EQ, OP_STRICT_NE, OP_SUB, OP_SUB_INT_IMM, OP_TO_ELEM_KEY, OP_USHR, PackedInstr,
    compute_needs_reg_init, lower_function,
};
use crate::{FileSystemLoader, MemoryLoader, ModuleLoader, ModuleSource};

/// Unified inline cache state stored per IC site in [`PreparedModule`],
/// shared by the VM and `sje_aot` runtime helpers while keeping
/// `#[repr(C)] ShapeIc` tables unchanged for inline machine-code access in
/// `sje_aot`.
#[derive(Clone, Copy, Debug, Default)]
pub enum VmIc {
    #[default]
    Uninit,
    /// Monomorphic own data property read/write cache on a fast-shape object.
    OwnSlot { shape_id: u32, slot: u32 },
    /// Monomorphic own data property read cache on one slot-backed object with property
    /// attributes, such as a built-in namespace object like `Math`. The entry is bound to
    /// the receiver `oid`, because a shape encodes property keys but not attributes: two
    /// objects with the same shape can have a data property and an accessor at the same
    /// slot. The entry is valid only while [`Heap::proto_set_version`] equals
    /// `attrs_version`, because a change to the attributes (for example, data to
    /// accessor) keeps the shape.
    OwnAttrsRead {
        gc_epoch: usize,
        oid: ObjId,
        shape_id: u32,
        slot: u32,
        attrs_version: u64,
    },
    /// 1-hop prototype-chain data property read cache.
    ProtoRead {
        gc_epoch: usize,
        recv_shape: u32,
        proto_oid: ObjId,
        proto_shape: u32,
        proto_slot: u32,
        /// `0` when the prototype was a fast-shape object. Otherwise the prototype has
        /// property attributes, and the entry is valid only while
        /// [`Heap::proto_set_version`] equals this value, because a change to the
        /// attributes (for example, data to accessor) keeps the shape.
        attrs_version: u64,
    },
    /// Monomorphic fast-shape transition store cache (adding a new own data property).
    TransitionStore {
        proto_set_version: u64,
        expected_proto: Option<ObjId>,
        from_shape: u32,
        to_shape: u32,
    },
}

/// Maximum number of inline fields handled by [`PureCtorFastPath`], matching
/// `Heap`'s 4-slot inline object pool.
pub const MAX_PURE_CTOR_FIELDS: usize = 4;

/// Sentinel in [`PureCtorFastPath::arg_indices`] indicating that the field uses
/// the corresponding entry from [`PureCtorFastPath::const_values`].
const PURE_CTOR_CONST_SRC: u16 = u16::MAX;

/// Sentinel in [`PreparedModule::pure_ctor_idx`] indicating that the function
/// is not a pure field-initializer constructor.
pub const NO_PURE_CTOR: u16 = u16::MAX;

const MAX_PURE_CTOR_REGS: usize = 32;
const MAX_PURE_CTOR_CODE_LEN: usize = 32;

/// Cached fast-path descriptor for a pure field-initializer constructor
/// (`this.k0 = v0; ...; this.k_{m-1} = v_{m-1};` with `1 <= m <= 4` distinct keys).
///
/// Hot cache-check and slot-mapping fields are grouped at the start so a cache
/// hit touches a single cache line.
#[derive(Clone, Copy, Debug)]
pub struct PureCtorFastPath {
    /// `Heap::proto_set_version` when `expected_proto` and `final_shape_id` were
    /// validated (`0` = uncached).
    pub proto_set_version: u64,
    /// Prototype object ID validated for this cached entry.
    pub expected_proto: ObjId,
    /// Pre-resolved shape ID obtained by adding `keys[..field_count]` from root shape `0`.
    pub final_shape_id: u32,
    /// Parameter index for each field, or `u16::MAX` when initialized from `const_values[i]`.
    pub arg_indices: [u16; MAX_PURE_CTOR_FIELDS],
    /// Number of initialized fields (`1..=MAX_PURE_CTOR_FIELDS`).
    pub field_count: u8,
    /// `true` when every field `i` reads directly from `args[i]`.
    pub all_identity_args: bool,
    /// Distinct property keys in initialization order (`keys[..field_count]`).
    pub keys: [StrId; MAX_PURE_CTOR_FIELDS],
    /// Constant primitive values used when `arg_indices[i] == u16::MAX`.
    pub const_values: [JsValue; MAX_PURE_CTOR_FIELDS],
}

impl PureCtorFastPath {
    /// Recognizes a pure field-initializer constructor with `1..=4` distinct static
    /// string keys, no branches/handlers/upvalues/local cells/rest/`arguments`,
    /// and a return value guaranteed to yield `this` under `new`.
    pub fn analyze(
        proto: &FunctionProto,
        str_ids: &[StrId],
        consts: &[JsValue],
        proto_key: StrId,
    ) -> Option<Self> {
        if proto.has_rest
            || proto.is_arrow
            || proto.is_generator
            || proto.is_async
            || proto.uses_arguments
            || proto.num_local_cells != 0
            || !proto.captured_params.is_empty()
            || !proto.upvalues.is_empty()
            || !proto.handlers.is_empty()
            || !proto.return_handlers.is_empty()
            || proto.code.is_empty()
            || proto.code.len() > MAX_PURE_CTOR_CODE_LEN
            || proto.arity > proto.num_regs
            || (proto.num_regs as usize) > MAX_PURE_CTOR_REGS
        {
            return None;
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum RegState {
            Unknown,
            This,
            Arg(u16),
            Const(JsValue),
        }

        let num_regs = proto.num_regs as usize;
        let arity = proto.arity as usize;
        let mut regs = [RegState::Unknown; MAX_PURE_CTOR_REGS];
        for (i, slot) in regs[..arity].iter_mut().enumerate() {
            *slot = RegState::Arg(i as u16);
        }
        for slot in &mut regs[arity..num_regs] {
            *slot = RegState::Const(JsValue::UNDEFINED);
        }

        let mut keys = [StrId(0); MAX_PURE_CTOR_FIELDS];
        let mut arg_indices = [PURE_CTOR_CONST_SRC; MAX_PURE_CTOR_FIELDS];
        let mut const_values = [JsValue::UNDEFINED; MAX_PURE_CTOR_FIELDS];
        let mut field_count = 0usize;
        let mut all_identity_args = true;

        for &instr in &proto.code {
            match instr {
                // Pure constructors run with a new object as `this`.
                Instr::Nop | Instr::CoerceThis => {}
                Instr::LoadThis { dst } => {
                    let d = dst as usize;
                    if d >= num_regs {
                        return None;
                    }
                    regs[d] = RegState::This;
                }
                Instr::Move { dst, src } => {
                    let (d, s) = (dst as usize, src as usize);
                    if d >= num_regs || s >= num_regs {
                        return None;
                    }
                    regs[d] = regs[s];
                }
                Instr::LoadUndef { dst } => {
                    let d = dst as usize;
                    if d >= num_regs {
                        return None;
                    }
                    regs[d] = RegState::Const(JsValue::UNDEFINED);
                }
                Instr::LoadNull { dst } => {
                    let d = dst as usize;
                    if d >= num_regs {
                        return None;
                    }
                    regs[d] = RegState::Const(JsValue::NULL);
                }
                Instr::LoadTrue { dst } => {
                    let d = dst as usize;
                    if d >= num_regs {
                        return None;
                    }
                    regs[d] = RegState::Const(JsValue::TRUE);
                }
                Instr::LoadFalse { dst } => {
                    let d = dst as usize;
                    if d >= num_regs {
                        return None;
                    }
                    regs[d] = RegState::Const(JsValue::FALSE);
                }
                Instr::LoadInt { dst, imm } => {
                    let d = dst as usize;
                    if d >= num_regs {
                        return None;
                    }
                    regs[d] = RegState::Const(JsValue::from_i32(imm));
                }
                Instr::LoadConst { dst, idx } => {
                    let d = dst as usize;
                    let &val = consts.get(idx as usize)?;
                    if d >= num_regs || val.is_object_like() {
                        return None;
                    }
                    regs[d] = RegState::Const(val);
                }
                Instr::SetProp { obj, key, val, .. } => {
                    let (o, v) = (obj as usize, val as usize);
                    if o >= num_regs || v >= num_regs || regs[o] != RegState::This {
                        return None;
                    }
                    if field_count >= MAX_PURE_CTOR_FIELDS {
                        return None;
                    }
                    let &key_id = str_ids.get(key as usize)?;
                    if key_id == proto_key || keys[..field_count].contains(&key_id) {
                        return None;
                    }
                    match regs[v] {
                        RegState::Arg(arg_idx) => {
                            if arg_idx as usize != field_count {
                                all_identity_args = false;
                            }
                            keys[field_count] = key_id;
                            arg_indices[field_count] = arg_idx;
                        }
                        RegState::Const(cval) => {
                            all_identity_args = false;
                            keys[field_count] = key_id;
                            arg_indices[field_count] = PURE_CTOR_CONST_SRC;
                            const_values[field_count] = cval;
                        }
                        RegState::This | RegState::Unknown => return None,
                    }
                    field_count += 1;
                }
                Instr::Return { val } => {
                    let v = val as usize;
                    if v >= num_regs || field_count == 0 {
                        return None;
                    }
                    match regs[v] {
                        RegState::This => {}
                        RegState::Const(cval) if !cval.is_object_like() => {}
                        _ => return None,
                    }
                    return Some(Self {
                        proto_set_version: 0,
                        expected_proto: ObjId(u32::MAX),
                        final_shape_id: 0,
                        arg_indices,
                        field_count: field_count as u8,
                        all_identity_args,
                        keys,
                        const_values,
                    });
                }
                _ => return None,
            }
        }

        None
    }

    /// Validates the prototype chain of `fid` and caches `(proto_set_version,
    /// proto_obj, final_shape_id)`. Returns `None` if any prototype in the chain
    /// can intercept setting one of `self.keys`.
    #[cold]
    #[inline(never)]
    pub fn prepare_cache_slow(&mut self, heap: &mut Heap, fid: FuncId) -> Option<(ObjId, u32)> {
        if heap.get_closure(fid).prototype_value.is_some() {
            // The instances inherit from an array, `Map`, `Set`, or function, or from
            // `%Object.prototype%` for another value. The cache holds an `ObjId`.
            return None;
        }
        let proto_obj = heap.closure_prototype(fid);
        let keys = &self.keys[..self.field_count as usize];
        if !heap.proto_chain_allows_fast_define(proto_obj, keys) {
            return None;
        }
        let final_shape_id = heap.resolve_shape_chain(keys)?;
        self.proto_set_version = heap.proto_set_version;
        self.expected_proto = proto_obj;
        self.final_shape_id = final_shape_id;
        Some((proto_obj, final_shape_id))
    }

    /// Allocates a pre-shaped inline object and populates its fields from `args`
    /// and/or constant values.
    #[inline(always)]
    pub fn alloc_instance(
        &self,
        heap: &mut Heap,
        proto_obj: ObjId,
        final_shape_id: u32,
        args: &[JsValue],
    ) -> ObjId {
        self.alloc_instance_inner::<true>(heap, proto_obj, final_shape_id, args)
    }

    /// No-limits fast path for [`Self::alloc_instance`].
    ///
    /// Caller must ensure `!heap.has_execution_limits()`.
    #[inline(always)]
    pub fn alloc_instance_no_limits(
        &self,
        heap: &mut Heap,
        proto_obj: ObjId,
        final_shape_id: u32,
        args: &[JsValue],
    ) -> ObjId {
        debug_assert!(!heap.has_execution_limits());
        self.alloc_instance_inner::<false>(heap, proto_obj, final_shape_id, args)
    }

    #[inline(always)]
    fn alloc_instance_inner<const CHECK_LIMITS: bool>(
        &self,
        heap: &mut Heap,
        proto_obj: ObjId,
        final_shape_id: u32,
        args: &[JsValue],
    ) -> ObjId {
        let count = self.field_count as usize;
        if self.all_identity_args && args.len() >= count {
            if CHECK_LIMITS {
                return heap.alloc_object_with_shape_inline(
                    Some(proto_obj),
                    final_shape_id,
                    &args[..count],
                );
            }
            return match count {
                1 => {
                    heap.alloc_object_with_shape_inline_fixed_no_limits(
                        Some(proto_obj),
                        final_shape_id,
                        [args[0]],
                    )
                    .0
                }
                2 => {
                    heap.alloc_object_with_shape_inline_fixed_no_limits(
                        Some(proto_obj),
                        final_shape_id,
                        [args[0], args[1]],
                    )
                    .0
                }
                _ => {
                    heap.alloc_object_with_shape_inline_no_limits(
                        Some(proto_obj),
                        final_shape_id,
                        &args[..count],
                    )
                    .0
                }
            };
        }
        self.alloc_instance_general::<CHECK_LIMITS>(heap, proto_obj, final_shape_id, args)
    }

    #[inline]
    fn alloc_instance_general<const CHECK_LIMITS: bool>(
        &self,
        heap: &mut Heap,
        proto_obj: ObjId,
        final_shape_id: u32,
        args: &[JsValue],
    ) -> ObjId {
        let count = self.field_count as usize;
        let mut vals = [JsValue::UNDEFINED; MAX_PURE_CTOR_FIELDS];
        let mut i = 0;
        while i < count {
            let arg_idx = self.arg_indices[i];
            vals[i] = if arg_idx == PURE_CTOR_CONST_SRC {
                self.const_values[i]
            } else {
                args.get(arg_idx as usize)
                    .copied()
                    .unwrap_or(JsValue::UNDEFINED)
            };
            i += 1;
        }
        if CHECK_LIMITS {
            heap.alloc_object_with_shape_inline(Some(proto_obj), final_shape_id, &vals[..count])
        } else {
            heap.alloc_object_with_shape_inline_no_limits(
                Some(proto_obj),
                final_shape_id,
                &vals[..count],
            )
            .0
        }
    }
}

/// Compact per-function metadata cached for fast VM call dispatch.
#[derive(Clone, Copy, Debug)]
pub struct PreparedFuncMeta {
    pub num_regs: u16,
    pub arity: u16,
    pub init_regs: u16,
    pub is_simple: bool,
    pub needs_reg_init: bool,
}

const _: () = {
    assert!(core::mem::size_of::<PreparedFuncMeta>() <= 8);
};

impl PreparedFuncMeta {
    #[inline]
    fn from_proto(proto: &FunctionProto) -> Self {
        let is_simple = !proto.has_rest
            && !proto.is_generator
            && !proto.is_async
            && proto.num_local_cells == 0
            && !proto.uses_arguments
            && proto.arity <= proto.num_regs;
        let needs_reg_init = compute_needs_reg_init(proto, is_simple);
        let init_regs = if needs_reg_init {
            proto.num_regs
        } else {
            proto.arity
        };
        Self {
            num_regs: proto.num_regs,
            arity: proto.arity,
            init_regs,
            is_simple,
            needs_reg_init,
        }
    }
}

/// Cached global property lookup entry in [`PreparedModule::global_cache`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GlobalCacheEntry {
    pub version: u64,
    pub value: JsValue,
}

impl GlobalCacheEntry {
    pub const EMPTY: Self = Self {
        version: 0,
        value: JsValue::UNDEFINED,
    };
}

const _: () = {
    assert!(core::mem::size_of::<GlobalCacheEntry>() == 16);
    assert!(core::mem::offset_of!(GlobalCacheEntry, version) == 0);
    assert!(core::mem::offset_of!(GlobalCacheEntry, value) == 8);
};

/// Runtime-prepared view of a [`CompiledModule`] with pre-interned strings,
/// pre-materialized `JsValue` constants, compact 8-byte lowered bytecode, and
/// per-function inline cache tables.
///
/// The backing tables are crate-private so external callers cannot shrink or
/// replace validated bytecode tables after preparation.
pub struct PreparedModule {
    pub(crate) module: CompiledModule,
    pub(crate) str_ids: Vec<StrId>,
    pub(crate) consts: Vec<JsValue>,
    pub(crate) ics: Vec<Vec<ShapeIc>>,
    pub(crate) vm_ics: Vec<Vec<VmIc>>,
    pub(crate) func_meta: Vec<PreparedFuncMeta>,
    pub(crate) pure_ctor_indices: Vec<u16>,
    pub(crate) pure_ctors: Vec<PureCtorFastPath>,
    pub(crate) pure_ctors_initialized: bool,
    pub(crate) packed_code: Vec<Vec<PackedInstr>>,
    pub(crate) global_cache: Vec<GlobalCacheEntry>,
    /// For each function, the [`Heap::globals_version`] at which the global binding of its
    /// name last held the function, which a `CallKnown` call of the function relies on.
    pub(crate) known_guard: Vec<Cell<u64>>,
    pub(crate) template_cache: Vec<JsValue>,
    /// The indices of [`Self::pure_ctors`] that no function uses, because released eval code
    /// held the function.
    free_pure_ctors: Vec<u16>,
}

/// Unused index ranges of one prepared table, in ascending order and never adjacent.
#[derive(Default)]
struct FreeRanges(Vec<Range<usize>>);

impl FreeRanges {
    /// Returns the start of `len` unused entries: the first free range that fits, or the end
    /// of the table of `table_len` entries. The caller must append when the start is the end.
    fn alloc(&mut self, len: usize, table_len: usize) -> usize {
        if len == 0 {
            return table_len;
        }
        let Some(idx) = self.0.iter().position(|range| range.len() >= len) else {
            return table_len;
        };
        let start = self.0[idx].start;
        self.0[idx].start += len;
        if self.0[idx].is_empty() {
            self.0.remove(idx);
        }
        start
    }

    /// Adds the unused entries `range`, and joins them with the neighboring free ranges.
    fn add(&mut self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        let first = self.0.partition_point(|free| free.end < range.start);
        let mut joined = range;
        let mut last = first;
        while last < self.0.len() && self.0[last].start <= joined.end {
            joined.start = joined.start.min(self.0[last].start);
            joined.end = joined.end.max(self.0[last].end);
            last += 1;
        }
        self.0.splice(first..last, [joined]);
    }

    /// Removes the free range that ends the table of `table_len` entries and returns the new
    /// length of the table.
    fn trim(&mut self, table_len: usize) -> usize {
        match self.0.last() {
            Some(last) if last.end == table_len => {
                let start = last.start;
                self.0.pop();
                start
            }
            _ => table_len,
        }
    }
}

/// The unused ranges of the tables of [`PreparedModule`] that released eval code left.
#[derive(Default)]
struct EvalFree {
    funcs: FreeRanges,
    strs: FreeRanges,
    consts: FreeRanges,
    sites: FreeRanges,
    source: FreeRanges,
}

/// The ranges that one module of run-time `eval` or `Function` code uses in the tables of
/// [`PreparedModule`].
struct EvalCode {
    funcs: Range<usize>,
    strs: Range<usize>,
    consts: Range<usize>,
    sites: Range<usize>,
    source: Range<usize>,
}

/// Returns the range of the `len` entries from `start` for [`EvalCode`]. An empty range starts
/// at 0, because the table can become shorter than `start` before the code is released.
fn eval_range(start: usize, len: usize) -> Range<usize> {
    if len == 0 { 0..0 } else { start..start + len }
}

/// The start of a module in each table of [`PreparedModule`].
#[derive(Clone, Copy)]
struct Placement {
    funcs: usize,
    strs: usize,
    consts: usize,
    sites: usize,
    source: usize,
}

/// Writes `items` into `table` from index `start`. The entries below the end of the table are
/// replaced, and the rest is appended.
fn place<T>(table: &mut Vec<T>, start: usize, items: impl IntoIterator<Item = T>) {
    for (idx, item) in (start..).zip(items) {
        if idx < table.len() {
            table[idx] = item;
        } else {
            table.push(item);
        }
    }
}

/// Returns whether the functions of `module` keep source text when the text of `module` is
/// placed at the byte offset `start`. The ranges of a function are `u32` byte offsets, so the
/// functions lose their source ranges when the text would grow past `u32::MAX` bytes.
fn keeps_source(module: &CompiledModule, start: usize) -> bool {
    module.functions.iter().any(|f| !f.source.is_empty())
        && u32::try_from(start)
            .ok()
            .zip(u32::try_from(module.source.len()).ok())
            .is_some_and(|(start, len)| start.checked_add(len).is_some())
}

/// The approximate bytes of tables that one function of run-time compiled code adds besides
/// its instructions.
const EVAL_FUNCTION_BYTES: usize = 512;

/// How many bytes of run-time compiled code count as one byte of heap allocation for the
/// collection trigger. The code stays until a collection, so an eval loop must not wait for
/// as many bytes as a loop that allocates objects.
const EVAL_CODE_GC_WEIGHT: usize = 8;

/// Returns the empty function that replaces the function of released run-time compiled code.
fn released_function_proto() -> FunctionProto {
    FunctionProto {
        name_str: 0,
        arity: 0,
        length: 0,
        has_rest: false,
        is_arrow: false,
        is_generator: false,
        is_async: false,
        is_method: false,
        is_class_constructor: false,
        uses_arguments: false,
        mapped_arguments: false,
        strict: false,
        num_regs: 0,
        num_local_cells: 0,
        captured_params: Vec::new(),
        upvalues: Vec::new(),
        ic_count: 0,
        handlers: Vec::new(),
        return_handlers: Vec::new(),
        source: Default::default(),
        code: Vec::new(),
    }
}

fn intern_utf16_literal(heap: &mut Heap, encoded: &str) -> JsValue {
    let units: Vec<u16> = encoded
        .as_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|hex| {
            u16::from_str_radix(
                std::str::from_utf8(hex).expect("validated hexadecimal digits"),
                16,
            )
            .expect("valid compiled UTF-16 literal")
        })
        .collect();
    let sid = heap.alloc_utf16(&units);
    JsValue::from_str_id(heap.intern_str_id(sid))
}

impl PreparedModule {
    /// Returns the underlying compiled bytecode module.
    #[inline]
    pub fn module(&self) -> &CompiledModule {
        &self.module
    }

    /// Returns the pre-interned string ID table.
    #[inline]
    pub fn str_ids(&self) -> &[StrId] {
        &self.str_ids
    }

    /// Returns the materialized constant pool.
    #[inline]
    pub fn consts(&self) -> &[JsValue] {
        &self.consts
    }

    /// Returns the per-name global lookup cache.
    #[inline]
    pub fn global_cache(&self) -> &[GlobalCacheEntry] {
        &self.global_cache
    }

    /// Returns the VM inline cache slice for `proto_id`.
    #[inline]
    pub fn vm_ics(&self, proto_id: usize) -> &[VmIc] {
        &self.vm_ics[proto_id]
    }

    /// Returns the pure constructor fast-path table index for `proto_id`, or
    /// [`NO_PURE_CTOR`] if the function is not eligible.
    #[inline]
    pub fn pure_ctor_idx(&self, proto_id: usize) -> u16 {
        self.pure_ctor_indices[proto_id]
    }

    /// Returns the analyzed pure constructor fast-path descriptors.
    #[inline]
    pub fn pure_ctors(&self) -> &[PureCtorFastPath] {
        &self.pure_ctors
    }
    /// Interns all module strings, lowers per-function 8-byte bytecode, and
    /// materializes constants onto `heap`.
    pub fn prepare(module: CompiledModule, heap: &mut Heap) -> Self {
        let str_ids: Vec<StrId> = module.strings.iter().map(|s| heap.intern(s)).collect();
        let consts: Vec<JsValue> = module
            .constants
            .iter()
            .map(|c| match *c {
                ConstValue::Int(i) => JsValue::from_i32(i),
                ConstValue::Float(f) => JsValue::from_f64(f),
                ConstValue::Str(idx) => JsValue::from_str_id(str_ids[idx as usize]),
                ConstValue::Utf16(idx) => intern_utf16_literal(heap, &module.strings[idx as usize]),
                ConstValue::Bool(b) => JsValue::from_bool(b),
                ConstValue::Null => JsValue::NULL,
                ConstValue::Undefined => JsValue::UNDEFINED,
                ConstValue::BigInt(idx) => {
                    let bi = sje_runtime::ops::parse_js_bigint_str(&module.strings[idx as usize])
                        .expect("valid compiled BigInt literal");
                    JsValue::from_bigint_id(heap.alloc_bigint(bi))
                }
            })
            .collect();
        let ics: Vec<Vec<ShapeIc>> = module
            .functions
            .iter()
            .map(|f| vec![ShapeIc::new(); f.ic_count as usize])
            .collect();
        let vm_ics: Vec<Vec<VmIc>> = module
            .functions
            .iter()
            .map(|f| vec![VmIc::Uninit; f.ic_count as usize])
            .collect();
        let func_meta: Vec<PreparedFuncMeta> = module
            .functions
            .iter()
            .map(PreparedFuncMeta::from_proto)
            .collect();
        let length_key = heap.well_known.length;
        let push_key = heap.well_known.push;
        let consts_len = consts.len();
        let funcs_len = module.functions.len();
        let packed_code: Vec<Vec<PackedInstr>> = module
            .functions
            .iter()
            .enumerate()
            .map(|(idx, f)| {
                let meta = func_meta[idx];
                lower_function(
                    f,
                    idx as u32,
                    meta.is_simple,
                    meta.init_regs,
                    funcs_len,
                    &str_ids,
                    consts_len,
                    length_key,
                    push_key,
                )
            })
            .collect();
        let global_cache = vec![GlobalCacheEntry::EMPTY; str_ids.len()];
        let template_cache = vec![JsValue::EMPTY; module.template_sites.len()];
        Self {
            module,
            str_ids,
            consts,
            ics,
            vm_ics,
            func_meta,
            pure_ctor_indices: vec![NO_PURE_CTOR; funcs_len],
            pure_ctors: Vec::new(),
            pure_ctors_initialized: false,
            packed_code,
            global_cache,
            known_guard: vec![Cell::new(0); funcs_len],
            template_cache,
            free_pure_ctors: Vec::new(),
        }
    }

    /// Returns whether the global binding of the name of the top-level function `proto_id`
    /// still holds that function, so that a `CallKnown` call of it runs the function that a
    /// call by name runs.
    #[inline(always)]
    pub fn known_function_bound(&self, heap: &Heap, proto_id: u32) -> bool {
        self.known_guard[proto_id as usize].get() == heap.globals_version
            || self.verify_known_function(heap, proto_id)
    }

    /// Returns the base pointer of the per-function guard versions that
    /// [`Self::known_function_bound`] compares with [`Heap::globals_version`]. Native code
    /// reads it to skip the binding check while no global binding changed. The pointer
    /// changes when [`Vm::append_module`] adds functions.
    pub fn known_guard_ptr(&self) -> *const u64 {
        self.known_guard.as_ptr().cast()
    }

    #[cold]
    #[inline(never)]
    fn verify_known_function(&self, heap: &Heap, proto_id: u32) -> bool {
        let name = self.module.functions[proto_id as usize].name_str;
        let bound = heap.global_holds_function(self.str_ids[name as usize], proto_id);
        if bound {
            self.known_guard[proto_id as usize].set(heap.globals_version);
        }
        bound
    }

    /// Populates [`Self::pure_ctors`] and [`Self::pure_ctor_indices`]
    /// once per module for VM and AOT constructor fast paths.
    pub fn init_pure_ctors(&mut self, proto_key: StrId) {
        if self.pure_ctors_initialized {
            return;
        }
        self.pure_ctors_initialized = true;
        self.analyze_pure_ctors_in(0..self.module.functions.len(), proto_key);
    }

    fn analyze_pure_ctors_in(&mut self, funcs: Range<usize>, proto_key: StrId) {
        for idx in funcs {
            let proto = &self.module.functions[idx];
            if self.free_pure_ctors.is_empty() && self.pure_ctors.len() >= NO_PURE_CTOR as usize {
                break;
            }
            if let Some(fast) =
                PureCtorFastPath::analyze(proto, &self.str_ids, &self.consts, proto_key)
            {
                let ctor_idx = match self.free_pure_ctors.pop() {
                    Some(free) => {
                        self.pure_ctors[free as usize] = fast;
                        free
                    }
                    None => {
                        self.pure_ctors.push(fast);
                        (self.pure_ctors.len() - 1) as u16
                    }
                };
                self.pure_ctor_indices[idx] = ctor_idx;
            }
        }
    }

    /// Clears the functions, strings, constants, template sites and source text of the eval
    /// code `code`, which nothing references. The entries stay in the tables as empty
    /// entries until the caller removes or reuses them.
    fn clear_eval_code(&mut self, code: &EvalCode) {
        for idx in code.funcs.clone() {
            self.module.functions[idx] = released_function_proto();
            self.packed_code[idx] = Vec::new();
            self.ics[idx] = Vec::new();
            self.vm_ics[idx] = Vec::new();
            let ctor_idx = core::mem::replace(&mut self.pure_ctor_indices[idx], NO_PURE_CTOR);
            if ctor_idx != NO_PURE_CTOR {
                self.free_pure_ctors.push(ctor_idx);
            }
        }
        for idx in code.strs.clone() {
            self.module.strings[idx] = String::new();
        }
        self.consts[code.consts.clone()].fill(JsValue::UNDEFINED);
        for site in &mut self.module.template_sites[code.sites.clone()] {
            *site = (Vec::new(), Vec::new());
        }
        self.template_cache[code.sites.clone()].fill(JsValue::EMPTY);
        // Spaces keep the text valid UTF-8 for the next code that reuses the range.
        let blank = " ".repeat(code.source.len());
        self.module
            .source
            .replace_range(code.source.clone(), &blank);
    }

    /// Removes the free ranges at the end of the tables.
    fn trim_free_tables(&mut self, free: &mut EvalFree) {
        let len = free.funcs.trim(self.module.functions.len());
        self.module.functions.truncate(len);
        self.packed_code.truncate(len);
        self.ics.truncate(len);
        self.vm_ics.truncate(len);
        self.func_meta.truncate(len);
        self.pure_ctor_indices.truncate(len);
        self.known_guard.truncate(len);
        let len = free.strs.trim(self.str_ids.len());
        self.str_ids.truncate(len);
        self.module.strings.truncate(len);
        self.global_cache.truncate(len);
        let len = free.consts.trim(self.consts.len());
        self.consts.truncate(len);
        self.module.constants.truncate(len);
        let len = free.sites.trim(self.module.template_sites.len());
        self.module.template_sites.truncate(len);
        self.template_cache.truncate(len);
        let len = free.source.trim(self.module.source.len());
        self.module.source.truncate(len);
    }
}

/// Returns an address on the host stack. Only differences between two results are useful.
#[inline(always)]
fn host_stack_position() -> usize {
    let marker = 0u8;
    std::hint::black_box(&marker) as *const u8 as usize
}

const NONE_U32: u32 = u32::MAX;
const NONE_U16: u16 = u16::MAX;
const MAX_CALL_DEPTH: usize = 10_000;
/// The default number of host stack bytes that nested interpreter loops may use.
///
/// The main thread of a process has at least 8 MiB of stack on Linux and macOS. The limit
/// leaves the rest for the host and for native functions that recurse without re-entering
/// the interpreter.
const DEFAULT_NATIVE_STACK_LIMIT: usize = 7 * 1024 * 1024;
const REG_WINDOW: usize = 256;
const INITIAL_REGS_LEN: usize = 512;

struct FrameRareData {
    local_cells: SmallVec<[UpvalueId; 4]>,
    construct_val: JsValue,
    new_target: JsValue,
    arguments_obj: Option<ObjId>,
    active_gen: Option<ObjId>,
    module_exports: Option<ObjId>,
}

impl Default for FrameRareData {
    fn default() -> Self {
        Self {
            local_cells: SmallVec::new(),
            construct_val: JsValue::UNDEFINED,
            new_target: JsValue::UNDEFINED,
            arguments_obj: None,
            active_gen: None,
            module_exports: None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CallFrame {
    base: u32,
    pc: u32,
    proto_id: u32,
    ret_dst: u16,
    rare_idx: u16,
    closure_id: u32,
    construct_obj: u32,
    this_val: JsValue,
}

const _: () = assert!(core::mem::size_of::<CallFrame>() == 32);

impl CallFrame {
    #[inline]
    fn closure_id(&self) -> Option<FuncId> {
        (self.closure_id != NONE_U32).then_some(FuncId(self.closure_id))
    }

    #[inline]
    fn default_new_target(&self) -> JsValue {
        if self.construct_obj != NONE_U32 && self.closure_id != NONE_U32 {
            JsValue::from_func_id(FuncId(self.closure_id))
        } else {
            JsValue::UNDEFINED
        }
    }
}

#[cold]
#[inline(never)]
fn grow_regs(regs_vec: &mut Vec<JsValue>, required: usize) {
    let target = required.max(regs_vec.len().saturating_mul(2));
    regs_vec.resize(target, JsValue::UNDEFINED);
}

#[inline(always)]
fn ensure_regs_len(regs_vec: &mut Vec<JsValue>, new_top: usize) {
    let required = new_top + REG_WINDOW;
    if required > regs_vec.len() {
        grow_regs(regs_vec, required);
    }
}

#[inline(always)]
fn reg_window(regs_vec: &mut [JsValue], base: usize) -> &mut [JsValue; REG_WINDOW] {
    debug_assert!(base + REG_WINDOW <= regs_vec.len());
    // SAFETY: Every active frame satisfies `base + REG_WINDOW <= regs_vec.len()`
    // via `Vm::new` (`INITIAL_REGS_LEN = 512`) and `ensure_regs_len`, and
    // `regs_vec` never shrinks.
    unsafe { &mut *(regs_vec.as_mut_ptr().add(base) as *mut [JsValue; REG_WINDOW]) }
}

#[cold]
#[inline(never)]
unsafe fn fill_regs_undef(ptr: *mut JsValue, count: usize) {
    // SAFETY: Caller guarantees `ptr..ptr.add(count)` is valid and writable.
    unsafe {
        std::slice::from_raw_parts_mut(ptr, count).fill(JsValue::UNDEFINED);
    }
}

#[cold]
#[inline(never)]
unsafe fn prepare_call_self_regs_general(
    ptr: *mut JsValue,
    caller_args_start: usize,
    new_base: usize,
    copy_n: usize,
    zero_regs: usize,
) {
    // SAFETY: Caller guarantees both ranges are in bounds and non-overlapping
    // (`caller_args_start + copy_n <= new_base`).
    unsafe {
        let dst = ptr.add(new_base);
        match copy_n {
            0 => {}
            1 => *dst = *ptr.add(caller_args_start),
            2 => {
                let src = ptr.add(caller_args_start);
                *dst = *src;
                *dst.add(1) = *src.add(1);
            }
            _ => std::ptr::copy_nonoverlapping(ptr.add(caller_args_start), dst, copy_n),
        }
        if zero_regs > 0 {
            std::slice::from_raw_parts_mut(dst.add(copy_n), zero_regs).fill(JsValue::UNDEFINED);
        }
    }
}

#[cold]
#[inline(never)]
fn resolve_rare_return(
    heap: &Heap,
    rare_frames: &mut Vec<FrameRareData>,
    rare_idx: u16,
    construct_obj: u32,
    closure_id: u32,
    mut ret_val: JsValue,
) -> Result<JsValue, InnerExit> {
    debug_assert_eq!(rare_idx as usize, rare_frames.len() - 1);
    let rare = rare_frames.pop().unwrap();
    if !rare.new_target.is_undefined()
        && closure_id != NONE_U32
        && heap.get_closure(FuncId(closure_id)).is_derived
    {
        if !ret_val.is_object_like() {
            if !ret_val.is_undefined() {
                return Err(InnerExit::DerivedReturnTypeError);
            }
            if rare.construct_val.is_undefined() {
                return Err(InnerExit::DerivedReturnRefError);
            }
            ret_val = rare.construct_val;
        }
    } else if !rare.construct_val.is_undefined() && !ret_val.is_object_like() {
        ret_val = rare.construct_val;
    } else if construct_obj != NONE_U32 && !ret_val.is_object_like() {
        ret_val = JsValue::from_obj_id(ObjId(construct_obj));
    }
    Ok(ret_val)
}

#[cold]
#[inline(never)]
fn push_simple_regs_slow(
    regs_vec: &mut Vec<JsValue>,
    regs_top: usize,
    caller_args_start: usize,
    copy_n: usize,
    num_regs: usize,
    init_regs: usize,
) -> (usize, usize) {
    let new_base = regs_top;
    let new_top = new_base + num_regs;
    ensure_regs_len(regs_vec, new_top);
    if copy_n > 0 {
        regs_vec.copy_within(caller_args_start..caller_args_start + copy_n, new_base);
    }
    if init_regs > copy_n {
        regs_vec[new_base + copy_n..new_base + init_regs].fill(JsValue::UNDEFINED);
    }
    (new_base, new_top)
}

#[inline(always)]
fn push_simple_regs<'a>(
    regs_vec: &'a mut Vec<JsValue>,
    regs_top: &mut usize,
    caller_args_start: usize,
    copy_n: usize,
    num_regs: usize,
    init_regs: usize,
) -> (usize, &'a mut [JsValue; REG_WINDOW]) {
    debug_assert!(copy_n <= init_regs && init_regs <= num_regs);
    let new_base = *regs_top;
    let new_top = new_base + num_regs;
    let required = new_top + REG_WINDOW;
    if required <= regs_vec.len() && copy_n <= 2 {
        debug_assert!(copy_n == 0 || caller_args_start + copy_n <= new_base);
        *regs_top = new_top;
        let ptr = regs_vec.as_mut_ptr();
        // SAFETY: `required = new_top + REG_WINDOW <= regs_vec.len()`,
        // `caller_args_start + copy_n <= new_base` when `copy_n > 0`, and
        // `copy_n <= init_regs <= num_regs`, so every read/write and the
        // returned `[JsValue; REG_WINDOW]` window are strictly in bounds.
        unsafe {
            match copy_n {
                0 => {}
                1 => {
                    *ptr.add(new_base) = *ptr.add(caller_args_start);
                }
                _ => {
                    *ptr.add(new_base) = *ptr.add(caller_args_start);
                    *ptr.add(new_base + 1) = *ptr.add(caller_args_start + 1);
                }
            }
            if init_regs > copy_n {
                cold_path();
                fill_regs_undef(ptr.add(new_base + copy_n), init_regs - copy_n);
            }
            let win = &mut *(ptr.add(new_base) as *mut [JsValue; REG_WINDOW]);
            (new_base, win)
        }
    } else {
        let (base, next_top) = push_simple_regs_slow(
            regs_vec,
            new_base,
            caller_args_start,
            copy_n,
            num_regs,
            init_regs,
        );
        *regs_top = next_top;
        (base, reg_window(regs_vec, base))
    }
}

enum FrameOutcome {
    Returned(JsValue),
    Yielded(JsValue),
    Awaited(JsValue),
}

enum InnerExit {
    Returned(JsValue),
    Terminated,
    CallKnown {
        dst: u8,
        args_start: u8,
        argc: u8,
        proto_id: u32,
    },
    Call {
        dst: u8,
        callee: u8,
        args_start: u8,
        argc: u32,
    },
    CallMethod(u32),
    Construct {
        dst: u8,
        callee: u8,
        args_start: u8,
        argc: u32,
    },
    Slow(u32),
    Orig(u32),
    GcSafepoint,
    DerivedReturnTypeError,
    DerivedReturnRefError,
}

#[inline(never)]
fn add_upval_int_imm_fast(
    heap: &mut Heap,
    closure_id: u32,
    upval_idx: usize,
    imm: i32,
) -> Option<JsValue> {
    let uid = *heap
        .closures
        .get(closure_id as usize)?
        .as_ref()?
        .upvalues
        .get(upval_idx)?;
    let cell = heap.upvalues.get_mut(uid.index())?;
    let v = cell.value;
    if v.is_i32()
        && let Some(sum) = v.as_i32_unchecked().checked_add(imm)
    {
        let out = JsValue::from_i32(sum);
        cell.value = out;
        Some(out)
    } else {
        None
    }
}

/// Returns `true` if `a == b` calls `ToPrimitive` on an object operand.
#[inline(always)]
fn loose_eq_needs_invoker(a: JsValue, b: JsValue) -> bool {
    a.is_object_like() != b.is_object_like() && !a.is_nullish() && !b.is_nullish()
}

#[inline(always)]
fn fast_less_than(a: JsValue, b: JsValue) -> Option<bool> {
    if a.is_i32() && b.is_i32() {
        Some(a.as_i32_unchecked() < b.as_i32_unchecked())
    } else {
        Some(a.as_number()? < b.as_number()?)
    }
}

#[inline(always)]
fn fast_less_eq(a: JsValue, b: JsValue) -> Option<bool> {
    if a.is_i32() && b.is_i32() {
        Some(a.as_i32_unchecked() <= b.as_i32_unchecked())
    } else {
        Some(a.as_number()? <= b.as_number()?)
    }
}

#[inline(never)]
fn vm_add_str_fast(heap: &mut Heap, a: JsValue, b: JsValue) -> Option<JsValue> {
    heap.add_str_fast(a, b)
}

#[inline(never)]
fn vm_define_own_prop_fast(heap: &mut Heap, obj: JsValue, key: StrId, val: JsValue) -> bool {
    if let Some(oid) = obj.as_obj_id()
        && heap.get_object(oid).is_fast_shape()
    {
        heap.define_fast_shape_prop(oid, key, val);
        true
    } else {
        false
    }
}

/// A static module dependency of a module before linking.
struct ModuleDepSpec {
    spec: String,
    is_json: bool,
    is_defer: bool,
}

/// A module request of a module: the key of the requested module, and whether the request is
/// in the defer phase (`import defer`).
type ModuleRequest = (String, bool);

struct LinkedModule {
    key: String,
    ns: ObjId,
    init_proto: u32,
    deps: Vec<ModuleRequest>,
    /// Whether the module record says that the module has a top-level `await`.
    has_tla: bool,
}

enum ModuleEvalState {
    Linked {
        imports: HashMap<String, ObjId>,
    },
    /// A linked module whose environment is initialized. `has_tla` is whether its body
    /// contains a top-level `await` (ECMA-262 [[HasTLA]]).
    Instantiated {
        eval_fn: JsValue,
        deps: Vec<ModuleRequest>,
        has_tla: bool,
    },
    Evaluating {
        eval_fn: JsValue,
    },
    /// A module whose body runs or waits for a dependency, because it has a top-level
    /// `await` or an asynchronous dependency (ECMA-262 status evaluating-async). It has an
    /// entry in `Vm::async_modules`.
    EvaluatingAsync {
        eval_fn: JsValue,
    },
    Evaluated,
    Failed(JsError),
}

/// A dynamic `import()` that waits for modules that are evaluating asynchronously before
/// it fulfills its promise.
struct ImportWait {
    promise: ObjId,
    /// The namespace object that fulfills the promise.
    namespace: ObjId,
    /// The keys of the modules that are not evaluated yet.
    awaiting: Vec<String>,
}

/// The asynchronous evaluation of a module (ECMA-262 [[AsyncEvaluation]],
/// [[PendingAsyncDependencies]], and [[AsyncParentModules]]).
struct AsyncModule {
    /// Orders the modules in the order in which their asynchronous evaluation started.
    order: u64,
    /// The number of dependencies that are not evaluated yet.
    pending: usize,
    /// The modules that wait for this module.
    parents: Vec<String>,
}

/// High-performance register bytecode virtual machine.
pub struct Vm {
    pub(crate) prepared: PreparedModule,
    script_referrer: Option<String>,
    regs: Vec<JsValue>,
    regs_top: usize,
    last_gc_collections: usize,
    frames: Vec<CallFrame>,
    rare_frames: Vec<FrameRareData>,
    module_cache: HashMap<String, ObjId>,
    module_key_by_ns: HashMap<ObjId, String>,
    /// The deferred namespace object of each module key that has one.
    deferred_namespaces: HashMap<String, ObjId>,
    /// The module requests of each instantiated module, and whether it has a top-level
    /// `await`. It stays after the module is evaluated.
    module_graph: HashMap<String, (Vec<ModuleRequest>, bool)>,
    /// The keys of the modules that are evaluating, in the order that their evaluation
    /// started.
    evaluation_stack: Vec<String>,
    /// For each evaluated module in a dependency cycle, the module that started the
    /// evaluation of the cycle (ECMA-262 [[CycleRoot]]). The cycle is complete when that
    /// module is evaluated.
    cycle_roots: HashMap<String, String>,
    /// The modules that have a top-level `await` or an asynchronous dependency and are not
    /// evaluated yet.
    async_modules: HashMap<String, AsyncModule>,
    /// The number of modules that started asynchronous evaluation.
    async_order: u64,
    import_waits: Vec<ImportWait>,
    module_meta: HashMap<String, ObjId>,
    virtual_modules: MemoryLoader,
    module_loader: Box<dyn ModuleLoader>,
    module_stack: Vec<String>,
    temp_roots: Vec<ObjId>,
    module_states: HashMap<String, ModuleEvalState>,
    module_records: ModuleRecords,
    /// The number of interpreter loops that are active on the host stack.
    native_depth: u32,
    /// The number of native frames that are active on the host stack outside an interpreter
    /// loop: compiled native code, and builtins that the host called directly. Their frames
    /// hold computed property keys in Rust locals, as an interpreter loop does, but they are
    /// not counted in `native_depth`.
    native_hosts: u32,
    /// The host stack position where the outermost active interpreter loop started.
    native_stack_base: usize,
    /// The number of host stack bytes that nested interpreter loops may use.
    native_stack_limit: usize,
    /// The code that `eval`, indirect eval and `Function` appended to [`Self::prepared`] and
    /// that is not released yet, in ascending order of its first function.
    eval_code: Vec<EvalCode>,
    /// The unused table ranges of released eval code, which the next eval code reuses.
    eval_free: EvalFree,
}

impl Vm {
    /// Prepare a VM with the default [`FileSystemLoader`].
    pub fn new(module: CompiledModule, heap: &mut Heap) -> Self {
        Self::with_module_loader(module, heap, FileSystemLoader)
    }

    /// Prepare a VM with a host loader. The VM only uses this loader and
    /// explicitly registered virtual modules for static and dynamic imports.
    pub fn with_module_loader(
        module: CompiledModule,
        heap: &mut Heap,
        loader: impl ModuleLoader + 'static,
    ) -> Self {
        let prepared = PreparedModule::prepare(module, heap);
        let mut regs = Vec::with_capacity(4096);
        regs.resize(INITIAL_REGS_LEN, JsValue::UNDEFINED);
        Self {
            prepared,
            script_referrer: None,
            regs,
            regs_top: 0,
            last_gc_collections: heap.gc_collections,
            frames: Vec::with_capacity(128),
            rare_frames: Vec::new(),
            module_cache: HashMap::new(),
            module_key_by_ns: HashMap::new(),
            deferred_namespaces: HashMap::new(),
            module_graph: HashMap::new(),
            evaluation_stack: Vec::new(),
            cycle_roots: HashMap::new(),
            async_modules: HashMap::new(),
            async_order: 0,
            import_waits: Vec::new(),
            module_meta: HashMap::new(),
            virtual_modules: MemoryLoader::default(),
            module_loader: Box::new(loader),
            module_stack: Vec::new(),
            temp_roots: Vec::new(),
            module_states: HashMap::new(),
            module_records: ModuleRecords::default(),
            native_depth: 0,
            native_hosts: 0,
            native_stack_base: 0,
            native_stack_limit: DEFAULT_NATIVE_STACK_LIMIT,
            eval_code: Vec::new(),
            eval_free: EvalFree::default(),
        }
    }

    /// Sets how many bytes of host stack nested interpreter loops may use. The default is
    /// 7 MiB.
    ///
    /// An interpreter loop starts for each call from a native function back into
    /// JavaScript, such as a getter, a `map` callback, or a Proxy trap, and for each async
    /// function and generator resume. When the loops use more than `bytes` below the
    /// outermost loop, the next call throws a `RangeError`. Set a value below the stack size
    /// of the thread that runs the VM, with room for the host and the native functions
    /// that are active.
    pub fn set_native_stack_limit(&mut self, bytes: usize) {
        self.native_stack_limit = bytes;
    }

    /// Records that native code runs on the host stack outside an interpreter loop. Its
    /// callbacks into the interpreter then count as nested for the collector, as they do
    /// under an interpreter loop. Call [`Self::leave_native_host`] when the native code
    /// returns.
    pub fn enter_native_host(&mut self) {
        self.native_hosts += 1;
    }

    /// Records that the native code that [`Self::enter_native_host`] announced has returned.
    pub fn leave_native_host(&mut self) {
        self.native_hosts -= 1;
    }

    #[inline]
    fn scrub_unused_regs(&mut self) {
        self.regs[self.regs_top..].fill(JsValue::UNDEFINED);
    }

    /// Returns a read-only view of the prepared bytecode tables.
    #[inline]
    pub fn prepared(&self) -> &PreparedModule {
        &self.prepared
    }

    /// Returns a fixed-length mutable slice of the global lookup cache.
    #[inline]
    pub fn global_cache_mut(&mut self) -> &mut [GlobalCacheEntry] {
        &mut self.prepared.global_cache
    }

    /// Returns fixed-length mutable slices of the AOT and VM IC tables for `proto_id`.
    #[inline]
    pub fn ic_slots_mut(&mut self, proto_id: usize) -> (&mut [ShapeIc], &mut [VmIc]) {
        (
            &mut self.prepared.ics[proto_id],
            &mut self.prepared.vm_ics[proto_id],
        )
    }

    /// Returns a fixed-length mutable slice of the VM IC table for `proto_id`.
    #[inline]
    pub fn vm_ics_mut(&mut self, proto_id: usize) -> &mut [VmIc] {
        &mut self.prepared.vm_ics[proto_id]
    }

    /// Returns mutable base pointers to each function's inline `ShapeIc` table.
    #[inline]
    pub fn ic_table_ptrs(&mut self) -> Vec<*mut ShapeIc> {
        self.prepared.ics.iter_mut().map(Vec::as_mut_ptr).collect()
    }

    /// Populates pure constructor fast-path descriptors once per module.
    #[inline]
    pub fn init_pure_ctors(&mut self, proto_key: StrId) {
        self.prepared.init_pure_ctors(proto_key);
    }

    /// Returns a mutable reference to the pure constructor fast-path descriptor at `ctor_idx`.
    #[inline]
    pub fn pure_ctor_mut(&mut self, ctor_idx: usize) -> &mut PureCtorFastPath {
        &mut self.prepared.pure_ctors[ctor_idx]
    }

    #[inline]
    fn sync_gc_epoch(&mut self, heap: &Heap) {
        if self.last_gc_collections != heap.gc_collections {
            cold_path();
            self.scrub_unused_regs();
            self.last_gc_collections = heap.gc_collections;
        }
    }

    #[inline]
    fn frame_rare(&self, frame_idx: usize) -> Option<&FrameRareData> {
        let idx = self.frames[frame_idx].rare_idx;
        (idx != NONE_U16).then(|| &self.rare_frames[idx as usize])
    }

    #[inline]
    fn ensure_top_frame_rare(&mut self, frame_idx: usize) -> &mut FrameRareData {
        debug_assert_eq!(frame_idx, self.frames.len() - 1);
        let idx = self.frames[frame_idx].rare_idx;
        if idx != NONE_U16 {
            &mut self.rare_frames[idx as usize]
        } else {
            assert!(self.rare_frames.len() < NONE_U16 as usize);
            let new_idx = self.rare_frames.len() as u16;
            self.rare_frames.push(FrameRareData::default());
            self.frames[frame_idx].rare_idx = new_idx;
            &mut self.rare_frames[new_idx as usize]
        }
    }

    #[inline]
    fn frame_new_target(&self, frame_idx: usize) -> JsValue {
        let frame = &self.frames[frame_idx];
        if let Some(rare) = self.frame_rare(frame_idx)
            && !rare.new_target.is_undefined()
        {
            return rare.new_target;
        }
        frame.default_new_target()
    }

    #[inline]
    fn frame_active_gen(&self, frame_idx: usize) -> Option<ObjId> {
        self.frame_rare(frame_idx).and_then(|r| r.active_gen)
    }

    #[inline]
    fn frame_module_exports(&self, frame_idx: usize) -> Option<ObjId> {
        self.frame_rare(frame_idx).and_then(|r| r.module_exports)
    }

    #[inline]
    fn pop_frame(&mut self) -> CallFrame {
        let frame = self.frames.pop().unwrap();
        if frame.rare_idx != NONE_U16 {
            debug_assert_eq!(frame.rare_idx as usize, self.rare_frames.len() - 1);
            self.rare_frames.pop();
        }
        self.regs_top = frame.base as usize;
        frame
    }

    #[inline]
    fn pop_frame_with_rare(&mut self) -> (CallFrame, Option<FrameRareData>) {
        let frame = self.frames.pop().unwrap();
        let rare = if frame.rare_idx != NONE_U16 {
            debug_assert_eq!(frame.rare_idx as usize, self.rare_frames.len() - 1);
            self.rare_frames.pop()
        } else {
            None
        };
        (frame, rare)
    }

    #[inline]
    fn unwind_frames_to(&mut self, target_depth: usize) {
        while self.frames.len() > target_depth {
            self.pop_frame();
        }
    }

    /// Register a virtual source that takes precedence over the configured loader.
    pub fn register_virtual_module(
        &mut self,
        specifier: impl Into<String>,
        source: impl Into<String>,
    ) {
        self.virtual_modules
            .insert(specifier, ModuleSource::Source(source.into()));
    }

    /// Executes the prepared module as an ES Module with `entry_path` as its referrer key,
    /// returning its module namespace object.
    pub fn run_module(&mut self, heap: &mut Heap, entry_path: &str) -> JsResult<ObjId> {
        let key = self.resolve_module_key(entry_path, None)?;
        if let Some(&ns) = self.module_cache.get(&key) {
            self.evaluate_module_by_key(heap, &key)?;
            return Ok(ns);
        }
        let root_deps: Vec<ModuleDepSpec> = self
            .prepared
            .module
            .module_deps
            .iter()
            .map(|d| ModuleDepSpec {
                spec: self.prepared.module.strings[d.spec as usize].clone(),
                is_json: d.is_json,
                is_defer: d.is_defer,
            })
            .collect();
        heap.check_execution()?;
        let ns = self.alloc_module_namespace(heap);
        self.module_cache.insert(key.clone(), ns);
        self.module_key_by_ns.insert(ns, key.clone());
        self.module_records.insert(
            &key,
            ModuleLinkRecord::Source(SourceRecord::from_compiled(&self.prepared.module)),
        );
        let mut newly_cached = vec![(key.clone(), ns)];
        let mut linked = Vec::new();
        let dep_keys =
            match self.link_module_deps(heap, &key, &root_deps, &mut linked, &mut newly_cached) {
                Ok(dep_keys) => dep_keys,
                Err(err) => {
                    self.rollback_modules(&newly_cached);
                    return Err(err);
                }
            };
        linked.push(LinkedModule {
            key: key.clone(),
            ns,
            init_proto: 0,
            deps: dep_keys,
            has_tla: self.prepared.module.module_record.has_top_level_await,
        });
        if let Err(err) = self.check_module_links(&linked) {
            self.rollback_modules(&newly_cached);
            return Err(err);
        }
        self.init_module_namespaces(heap, &newly_cached);
        // The jobs that the modules queued before the failure still run, as in an ES module
        // entry point of Node.js, whose evaluation failure is a promise rejection.
        let evaluated = self.instantiate_and_evaluate_modules(heap, &linked, &newly_cached, &key);
        let drained = if heap.has_pending_microtask_work() {
            heap.drain_microtasks(self)
        } else {
            Ok(())
        };
        evaluated?;
        drained?;
        // The module stays unevaluated when an `await` in its graph never settles.
        match self.module_states.get(&key) {
            Some(ModuleEvalState::Failed(err)) => Err(err.clone()),
            _ => Ok(ns),
        }
    }

    fn alloc_module_namespace(&self, heap: &mut Heap) -> ObjId {
        heap.alloc_module_namespace()
    }

    fn current_module_key(&self) -> Option<&str> {
        for frame in self.frames.iter().rev() {
            if frame.rare_idx != NONE_U16
                && let Some(ns) = self.rare_frames[frame.rare_idx as usize].module_exports
                && let Some(key) = self.module_key_by_ns.get(&ns)
            {
                return Some(key.as_str());
            }
        }
        self.module_stack
            .last()
            .map(String::as_str)
            .or(self.script_referrer.as_deref())
    }

    fn resolve_module_key(&self, spec: &str, referrer: Option<&str>) -> JsResult<String> {
        if let Some(key) = self.virtual_modules.find(spec, referrer) {
            return Ok(key);
        }
        self.module_loader
            .resolve_with_cache(spec, referrer, &|key| self.module_cache.contains_key(key))
    }

    fn rollback_modules(&mut self, entries: &[(String, ObjId)]) {
        for (key, ns) in entries {
            self.module_cache.remove(key);
            self.module_key_by_ns.remove(ns);
            self.deferred_namespaces.remove(key);
            self.module_graph.remove(key);
            self.module_states.remove(key);
            self.module_records.remove(key);
        }
    }

    /// Resolves the imports and indirect exports of each newly linked module before any module
    /// code runs (ECMA-262 InitializeEnvironment steps 1 and 7).
    fn check_module_links(&self, linked: &[LinkedModule]) -> JsResult<()> {
        linked
            .iter()
            .try_for_each(|m| self.module_records.check_links(&m.key))
    }

    /// Sets the exports of the namespace object of each newly linked module from the
    /// resolved exports of the module graph.
    fn init_module_namespaces(&mut self, heap: &mut Heap, newly_cached: &[(String, ObjId)]) {
        for (key, ns) in newly_cached {
            // Create the deferred namespace objects that the exports name first.
            let deferred: Vec<String> = self
                .module_records
                .namespace_exports(key)
                .into_iter()
                .filter_map(|(_, target)| match target {
                    ExportTarget::Namespace {
                        module,
                        deferred: true,
                    } => Some(module.to_owned()),
                    _ => None,
                })
                .collect();
            for module in deferred {
                self.deferred_namespace(heap, &module);
            }
            let exports = self
                .module_records
                .namespace_exports(key)
                .into_iter()
                .filter_map(|(name, target)| {
                    let binding = match target {
                        ExportTarget::Local { module, name } => ModuleBinding::Local {
                            module: *self.module_cache.get(module)?,
                            name: heap.intern(name),
                        },
                        ExportTarget::Namespace {
                            module,
                            deferred: false,
                        } => ModuleBinding::Namespace(*self.module_cache.get(module)?),
                        ExportTarget::Namespace {
                            module,
                            deferred: true,
                        } => ModuleBinding::Namespace(*self.deferred_namespaces.get(module)?),
                    };
                    Some((heap.intern(name), binding))
                })
                .collect();
            heap.set_module_exports(*ns, exports);
        }
    }

    /// Returns the deferred namespace object of the module `key` (ECMA-262 GetModuleNamespace
    /// with the phase `defer`), and creates it on the first call. Returns `None` when the
    /// module is not loaded.
    fn deferred_namespace(&mut self, heap: &mut Heap, key: &str) -> Option<ObjId> {
        if let Some(&ns) = self.deferred_namespaces.get(key) {
            return Some(ns);
        }
        let eager = *self.module_cache.get(key)?;
        let ns = heap.alloc_deferred_module_namespace(eager);
        self.deferred_namespaces.insert(key.to_owned(), ns);
        Some(ns)
    }

    fn link_module_deps(
        &mut self,
        heap: &mut Heap,
        referrer: &str,
        deps: &[ModuleDepSpec],
        linked: &mut Vec<LinkedModule>,
        newly_cached: &mut Vec<(String, ObjId)>,
    ) -> JsResult<Vec<ModuleRequest>> {
        let mut dep_keys = Vec::with_capacity(deps.len());
        let mut imports = HashMap::with_capacity(deps.len());
        let mut requests = HashMap::with_capacity(deps.len());
        for dep in deps {
            let dep_key = self.resolve_module_key(&dep.spec, Some(referrer))?;
            let ns =
                self.link_module_recursive(heap, &dep_key, dep.is_json, linked, newly_cached)?;
            imports.insert(dep.spec.clone(), ns);
            requests.insert(dep.spec.clone(), dep_key.clone());
            dep_keys.push((dep_key, dep.is_defer));
        }
        self.module_records.set_requests(referrer, requests);
        self.module_states
            .insert(referrer.to_owned(), ModuleEvalState::Linked { imports });
        Ok(dep_keys)
    }

    fn link_module_recursive(
        &mut self,
        heap: &mut Heap,
        key: &str,
        is_json: bool,
        linked: &mut Vec<LinkedModule>,
        newly_cached: &mut Vec<(String, ObjId)>,
    ) -> JsResult<ObjId> {
        heap.check_execution()?;
        if let Some(&ns) = self.module_cache.get(key) {
            return Ok(ns);
        }
        let source = match self.virtual_modules.get(key) {
            Some(source) => source,
            None => self.module_loader.load(key)?,
        };
        let ns = self.alloc_module_namespace(heap);
        self.module_cache.insert(key.to_owned(), ns);
        self.module_key_by_ns.insert(ns, key.to_owned());
        newly_cached.push((key.to_owned(), ns));

        let compiled = match source {
            ModuleSource::Source(text) if !is_json => compile_module_source(&text, key)
                .map_err(|e| JsError::syntax_error(e.to_string()))?,
            ModuleSource::Json(text) | ModuleSource::Source(text) => {
                let parsed = sje_runtime::json::json_parse(heap, &text)?;
                let def_key = heap.intern("default");
                heap.set_module_binding(ns, def_key, parsed);
                self.module_records
                    .insert(key, ModuleLinkRecord::Synthetic(vec!["default".to_owned()]));
                self.module_states
                    .insert(key.to_owned(), ModuleEvalState::Evaluated);
                return Ok(ns);
            }
            ModuleSource::Compiled(module) => *module,
            ModuleSource::Host(init) => {
                let mut names = Vec::new();
                for (name, value) in init(heap)? {
                    let name_id = heap.intern(&name);
                    heap.set_module_binding(ns, name_id, value);
                    names.push(name);
                }
                self.module_records
                    .insert(key, ModuleLinkRecord::Synthetic(names));
                self.module_states
                    .insert(key.to_owned(), ModuleEvalState::Evaluated);
                return Ok(ns);
            }
        };
        let deps: Vec<ModuleDepSpec> = compiled
            .module_deps
            .iter()
            .map(|d| ModuleDepSpec {
                spec: compiled.strings[d.spec as usize].clone(),
                is_json: d.is_json,
                is_defer: d.is_defer,
            })
            .collect();
        self.module_records.insert(
            key,
            ModuleLinkRecord::Source(SourceRecord::from_compiled(&compiled)),
        );
        let has_tla = compiled.module_record.has_top_level_await;
        let init_proto = self.append_module(compiled, heap);

        let dep_keys = self.link_module_deps(heap, key, &deps, linked, newly_cached)?;
        linked.push(LinkedModule {
            key: key.to_owned(),
            ns,
            init_proto,
            deps: dep_keys,
            has_tla,
        });
        Ok(ns)
    }

    fn instantiate_and_evaluate_modules(
        &mut self,
        heap: &mut Heap,
        linked: &[LinkedModule],
        newly_cached: &[(String, ObjId)],
        root_key: &str,
    ) -> JsResult<()> {
        self.instantiate_modules(heap, linked, newly_cached)?;
        // Phase 2: Evaluate module bodies in DFS post-order (dependencies before dependents).
        self.evaluate_module_by_key(heap, root_key)
    }

    /// Phase 1b: Instantiates every newly linked module before evaluating any body.
    fn instantiate_modules(
        &mut self,
        heap: &mut Heap,
        linked: &[LinkedModule],
        newly_cached: &[(String, ObjId)],
    ) -> JsResult<()> {
        for m in linked {
            self.module_stack.push(m.key.clone());
            let init_res = self.call_module_proto(heap, m.init_proto, m.ns);
            self.module_stack.pop();
            match init_res {
                Ok(eval_fn) => {
                    let has_tla = m.has_tla || self.has_top_level_await(heap, eval_fn);
                    self.module_graph
                        .insert(m.key.clone(), (m.deps.clone(), has_tla));
                    self.module_states.insert(
                        m.key.clone(),
                        ModuleEvalState::Instantiated {
                            eval_fn,
                            deps: m.deps.clone(),
                            has_tla,
                        },
                    );
                }
                Err(err) => {
                    self.rollback_modules(newly_cached);
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Returns whether the module body function `eval_fn` contains a top-level `await`,
    /// including the asynchronous disposal of an `await using` declaration. A module
    /// compiled before the module record had the top-level `await` flag needs this scan.
    fn has_top_level_await(&self, heap: &Heap, eval_fn: JsValue) -> bool {
        let Some(fid) = eval_fn.as_func_id() else {
            return false;
        };
        let proto_id = heap.get_closure(fid).proto_id as usize;
        self.prepared.module.functions[proto_id]
            .code
            .iter()
            .any(|instr| {
                matches!(
                    instr,
                    Instr::Await { .. } | Instr::Dispose { is_async: true, .. }
                )
            })
    }

    /// ECMA-262 GatherAsynchronousTransitiveDependencies: appends to `out`, in post order,
    /// the modules that the module `key` depends on and that a defer phase import must
    /// evaluate first. These are the modules with a top-level `await` that are not
    /// evaluated without an error, and the modules that are evaluating or that are in a
    /// cycle that is evaluating. The search stops at each such module and at each module
    /// whose cycle is evaluated.
    fn gather_async_deps(&self, key: &str, seen: &mut Vec<String>, out: &mut Vec<String>) {
        if seen.iter().any(|k| k == key) {
            return;
        }
        seen.push(key.to_owned());
        let Some((deps, has_tla)) = self.module_graph.get(key) else {
            return;
        };
        let collect = match self.module_states.get(key) {
            Some(ModuleEvalState::Instantiated { .. }) => *has_tla,
            Some(ModuleEvalState::Evaluating { .. } | ModuleEvalState::EvaluatingAsync { .. }) => {
                true
            }
            Some(ModuleEvalState::Evaluated) => !self.is_cycle_evaluated(key),
            Some(ModuleEvalState::Failed(_)) => *has_tla,
            Some(ModuleEvalState::Linked { .. }) | None => return,
        };
        if collect {
            if !out.iter().any(|k| k == key) {
                out.push(key.to_owned());
            }
            return;
        }
        if !matches!(
            self.module_states.get(key),
            Some(ModuleEvalState::Instantiated { .. })
        ) {
            return;
        }
        for (dep, _) in deps {
            self.gather_async_deps(dep, seen, out);
        }
    }

    /// Returns whether the evaluated module `key` is not in a cycle whose first module is
    /// still evaluating (ECMA-262 IsModuleSCCEvaluated).
    fn is_cycle_evaluated(&self, key: &str) -> bool {
        self.cycle_root_chain(key).iter().all(|root| {
            !matches!(
                self.module_states.get(*root),
                Some(ModuleEvalState::Evaluating { .. } | ModuleEvalState::EvaluatingAsync { .. })
            )
        })
    }

    /// Returns whether the module `key`, or a cycle root of it, is still evaluating, so that
    /// the module is on the evaluation stack of ECMA-262 InnerModuleEvaluation.
    fn is_cycle_open(&self, key: &str) -> bool {
        std::iter::once(key)
            .chain(self.cycle_root_chain(key))
            .any(|module| {
                matches!(
                    self.module_states.get(module),
                    Some(ModuleEvalState::Evaluating { .. })
                )
            })
    }

    /// Returns the error of the cycle root of the module `key`, when the cycle root failed.
    fn cycle_root_error(&self, key: &str) -> Option<JsError> {
        let root = self.cycle_root_chain(key).last().copied().unwrap_or(key);
        match self.module_states.get(root) {
            Some(ModuleEvalState::Failed(err)) => Some(err.clone()),
            _ => None,
        }
    }

    /// Returns the cycle roots of the module `key`, then the cycle roots of that root, and
    /// so on. Overlapping cycles can record a module whose own cycle is not complete as the
    /// root of another cycle.
    fn cycle_root_chain(&self, key: &str) -> Vec<&str> {
        let mut chain: Vec<&str> = Vec::new();
        let mut cur = key;
        while let Some(root) = self.cycle_roots.get(cur) {
            if root == key || chain.contains(&root.as_str()) {
                break;
            }
            chain.push(root);
            cur = root;
        }
        chain
    }

    /// ECMA-262 ReadyForSyncExecution: returns whether the module `key` and its dependencies
    /// can be evaluated synchronously. A module that is evaluating, or that has a top-level
    /// `await` and is not evaluated, cannot.
    fn ready_for_sync_execution(&self, key: &str, seen: &mut Vec<String>) -> bool {
        if seen.iter().any(|k| k == key) {
            return true;
        }
        seen.push(key.to_owned());
        match self.module_states.get(key) {
            Some(ModuleEvalState::Evaluating { .. } | ModuleEvalState::EvaluatingAsync { .. }) => {
                false
            }
            // A module in a cycle is evaluating until the whole cycle is evaluated.
            Some(ModuleEvalState::Evaluated) => self.is_cycle_evaluated(key),
            Some(ModuleEvalState::Instantiated { deps, has_tla, .. }) => {
                !*has_tla
                    && deps
                        .iter()
                        .all(|(dep, _)| self.ready_for_sync_execution(dep, seen))
            }
            Some(ModuleEvalState::Linked { .. } | ModuleEvalState::Failed(_)) | None => true,
        }
    }

    /// ECMA-262 EvaluateModuleSync for the module with namespace object `ns`: evaluates the
    /// module for an access to its deferred namespace object.
    fn evaluate_module_sync_by_ns(&mut self, heap: &mut Heap, ns: ObjId) -> JsResult<()> {
        let Some(key) = self.module_key_by_ns.get(&ns).cloned() else {
            return Ok(());
        };
        if !self.ready_for_sync_execution(&key, &mut Vec::new()) {
            return Err(JsError::type_error(format!(
                "Cannot evaluate the deferred module '{key}' synchronously, because it or one of its dependencies is evaluating or uses top-level await"
            )));
        }
        self.evaluate_module_by_key(heap, &key)
    }

    /// Returns the modules that the module requests `deps` make evaluate, in order
    /// (ECMA-262 InnerModuleEvaluation step 11). A request in the defer phase evaluates
    /// only the asynchronous dependencies of the requested module.
    fn evaluation_list(&self, deps: &[ModuleRequest]) -> Vec<String> {
        let mut list: Vec<String> = Vec::with_capacity(deps.len());
        for (dep, is_defer) in deps {
            if *is_defer {
                let mut gathered = Vec::new();
                self.gather_async_deps(dep, &mut Vec::new(), &mut gathered);
                for module in gathered {
                    if !list.contains(&module) {
                        list.push(module);
                    }
                }
            } else if !list.contains(dep) {
                list.push(dep.clone());
            }
        }
        list
    }

    fn evaluate_module_by_key(&mut self, heap: &mut Heap, key: &str) -> JsResult<()> {
        heap.check_execution()?;
        let (eval_fn, deps, has_tla) = match self.module_states.get(key) {
            Some(ModuleEvalState::Evaluated | ModuleEvalState::EvaluatingAsync { .. }) => {
                // A module of a cycle fails when the cycle root failed.
                return self.cycle_root_error(key).map_or(Ok(()), Err);
            }
            Some(ModuleEvalState::Evaluating { .. } | ModuleEvalState::Linked { .. }) | None => {
                return Ok(());
            }
            Some(ModuleEvalState::Failed(err)) => return Err(err.clone()),
            Some(ModuleEvalState::Instantiated {
                eval_fn,
                deps,
                has_tla,
            }) => (*eval_fn, self.evaluation_list(deps), *has_tla),
        };

        // Keep `eval_fn` rooted while dependencies evaluate and block cyclic re-entry.
        self.module_states
            .insert(key.to_owned(), ModuleEvalState::Evaluating { eval_fn });
        let index = self.evaluation_stack.len();
        self.evaluation_stack.push(key.to_owned());
        // The lowest evaluation stack index of a module in the same cycle as `key`.
        let mut cycle_index = index;

        // Returns whether the body of the module runs asynchronously.
        let res = (|| -> JsResult<bool> {
            for dep_key in &deps {
                if let Some(pos) = self.evaluation_stack.iter().position(|k| k == dep_key) {
                    cycle_index = cycle_index.min(pos);
                    continue;
                }
                self.evaluate_module_by_key(heap, dep_key)?;
                for root in self.cycle_root_chain(dep_key) {
                    if let Some(pos) = self.evaluation_stack.iter().position(|k| k == root) {
                        cycle_index = cycle_index.min(pos);
                    }
                }
            }
            // A module waits for the dependencies that are still evaluating asynchronously,
            // and for the cycle roots of the dependencies that are evaluated or in a cycle
            // (ECMA-262 InnerModuleEvaluation step 11.d). A dependency in a cycle that still
            // evaluates stands for itself, because its cycle root is not known yet.
            let mut pending: Vec<String> = Vec::new();
            for dep in &deps {
                let open = self.is_cycle_open(dep);
                let chain = if open {
                    Vec::new()
                } else {
                    self.cycle_root_chain(dep)
                };
                for module in std::iter::once(dep.as_str()).chain(chain) {
                    if self.async_modules.contains_key(module)
                        && !pending.iter().any(|k| k == module)
                    {
                        pending.push(module.to_owned());
                    }
                }
            }
            if has_tla || !pending.is_empty() {
                self.async_order += 1;
                for dep in &pending {
                    if let Some(dep) = self.async_modules.get_mut(dep) {
                        dep.parents.push(key.to_owned());
                    }
                }
                self.async_modules.insert(
                    key.to_owned(),
                    AsyncModule {
                        order: self.async_order,
                        pending: pending.len(),
                        parents: Vec::new(),
                    },
                );
                self.module_states
                    .insert(key.to_owned(), ModuleEvalState::EvaluatingAsync { eval_fn });
                if pending.is_empty() {
                    self.execute_async_module(heap, key)?;
                }
                return Ok(true);
            }
            self.execute_module_body(heap, key, eval_fn)?;
            Ok(false)
        })();
        self.evaluation_stack.truncate(index);
        let is_async = match res {
            Ok(is_async) => is_async,
            Err(err) => {
                self.fail_open_cycle_members(&err);
                self.async_modules.remove(key);
                self.module_states
                    .insert(key.to_owned(), ModuleEvalState::Failed(err.clone()));
                return Err(err);
            }
        };
        if cycle_index < index {
            self.cycle_roots
                .insert(key.to_owned(), self.evaluation_stack[cycle_index].clone());
        }
        if !is_async {
            self.module_states
                .insert(key.to_owned(), ModuleEvalState::Evaluated);
        }
        Ok(())
    }

    /// Fails the modules that are in a cycle that still evaluates, when a module on the
    /// evaluation stack fails. ECMA-262 Evaluate gives every module that is still on the stack
    /// the error, including the evaluated members of the cycle.
    fn fail_open_cycle_members(&mut self, err: &JsError) {
        let members: Vec<String> = self
            .module_states
            .iter()
            .filter(|(key, state)| {
                matches!(
                    state,
                    ModuleEvalState::Evaluated | ModuleEvalState::EvaluatingAsync { .. }
                ) && self.is_cycle_open(key)
            })
            .map(|(key, _)| key.clone())
            .collect();
        for member in members {
            self.async_modules.remove(&member);
            self.module_states
                .insert(member, ModuleEvalState::Failed(err.clone()));
        }
    }

    /// Runs the body of the module `key` that has no top-level `await`, to the end.
    fn execute_module_body(
        &mut self,
        heap: &mut Heap,
        key: &str,
        eval_fn: JsValue,
    ) -> JsResult<()> {
        let Some(fid) = eval_fn.as_func_id() else {
            return Ok(());
        };
        let eval_proto = heap.get_closure(fid).proto_id;
        self.module_stack.push(key.to_owned());
        let eval_res = self.call_proto(heap, eval_proto, Some(fid), JsValue::UNDEFINED, &[], None);
        self.module_stack.pop();
        eval_res.map(|_| ())
    }

    /// ECMA-262 ExecuteAsyncModule: starts the body of the module `key` as an async
    /// function. The body runs to its first `await`, and the module is evaluated when the
    /// promise of the body settles.
    fn execute_async_module(&mut self, heap: &mut Heap, key: &str) -> JsResult<()> {
        let Some(&ModuleEvalState::EvaluatingAsync { eval_fn }) = self.module_states.get(key)
        else {
            return Ok(());
        };
        let (Some(fid), Some(&ns)) = (eval_fn.as_func_id(), self.module_cache.get(key)) else {
            return self.async_module_fulfilled(heap, key);
        };
        let eval_proto = heap.get_closure(fid).proto_id;
        self.module_stack.push(key.to_owned());
        let promise =
            self.start_async_function(heap, eval_proto, Some(fid), JsValue::UNDEFINED, &[]);
        self.module_stack.pop();
        if let Some(promise) = promise?.as_obj_id() {
            heap.attach_promise_reaction(promise, PromiseReaction::ModuleAsync { namespace: ns });
        }
        Ok(())
    }

    /// ECMA-262 AsyncModuleExecutionFulfilled: marks the module `key` evaluated, and runs the
    /// modules that waited only for it.
    fn async_module_fulfilled(&mut self, heap: &mut Heap, key: &str) -> JsResult<()> {
        let Some(module) = self.complete_async_module(heap, key) else {
            return Ok(());
        };
        let mut ready = Vec::new();
        self.gather_available_ancestors(module.parents, &mut ready);
        ready.sort_by_key(|m| self.async_modules[m].order);
        for module in ready {
            // An earlier module of the list can fail this one.
            let Some(&ModuleEvalState::EvaluatingAsync { eval_fn }) =
                self.module_states.get(&module)
            else {
                continue;
            };
            if self.module_graph.get(&module).is_some_and(|(_, tla)| *tla) {
                if let Err(err) = self.execute_async_module(heap, &module) {
                    self.async_module_rejected(heap, &module, err);
                }
            } else {
                match self.execute_module_body(heap, &module, eval_fn) {
                    Ok(()) => {
                        self.complete_async_module(heap, &module);
                    }
                    Err(err) => self.async_module_rejected(heap, &module, err),
                }
            }
        }
        Ok(())
    }

    /// Marks the module `key` evaluated. Returns its asynchronous evaluation, or `None` when
    /// the module was not evaluating asynchronously.
    fn complete_async_module(&mut self, heap: &mut Heap, key: &str) -> Option<AsyncModule> {
        let module = self.async_modules.remove(key)?;
        self.module_states
            .insert(key.to_owned(), ModuleEvalState::Evaluated);
        self.import_waits.retain_mut(|wait| {
            wait.awaiting.retain(|k| k != key);
            if !wait.awaiting.is_empty() {
                return true;
            }
            heap.fulfill_promise_direct(wait.promise, JsValue::from_obj_id(wait.namespace));
            false
        });
        Some(module)
    }

    /// ECMA-262 GatherAvailableAncestors: appends to `ready` the modules of `parents`, which
    /// wait for an evaluated module, and their ancestors that have no other dependency to
    /// wait for. The modules without a top-level `await` evaluate in the same job, so their
    /// ancestors become available too.
    fn gather_available_ancestors(&mut self, parents: Vec<String>, ready: &mut Vec<String>) {
        for parent in parents {
            if ready.contains(&parent) {
                continue;
            }
            // A module in a cycle whose root failed never runs.
            if self.cycle_root_error(&parent).is_some() {
                continue;
            }
            let Some(entry) = self.async_modules.get_mut(&parent) else {
                continue;
            };
            entry.pending -= 1;
            if entry.pending > 0 {
                continue;
            }
            ready.push(parent.clone());
            if !self.module_graph.get(&parent).is_some_and(|(_, tla)| *tla) {
                let grandparents = self.async_modules[&parent].parents.clone();
                self.gather_available_ancestors(grandparents, ready);
            }
        }
    }

    /// ECMA-262 AsyncModuleExecutionRejected: fails the module `key` and the modules that
    /// wait for it with `err`.
    fn async_module_rejected(&mut self, heap: &mut Heap, key: &str, err: JsError) {
        let Some(module) = self.async_modules.remove(key) else {
            return;
        };
        let err = match err {
            err @ JsError::Thrown(_) => err,
            err => JsError::Thrown(error_to_js_value(heap, err)),
        };
        self.module_states
            .insert(key.to_owned(), ModuleEvalState::Failed(err.clone()));
        if let JsError::Thrown(reason) = err {
            self.import_waits.retain(|wait| {
                let waits = wait.awaiting.iter().any(|k| k == key);
                if waits {
                    heap.reject_promise(wait.promise, reason);
                }
                !waits
            });
        }
        for parent in module.parents {
            self.async_module_rejected(heap, &parent, err.clone());
        }
    }

    /// Returns the error of the evaluation of the module with namespace object `ns`, when the
    /// evaluation failed. A module with a top-level `await` can fail after
    /// [`Self::import_module`] returned, so the caller checks again after it drove the
    /// microtasks.
    pub fn module_evaluation_error(&self, ns: ObjId) -> Option<JsError> {
        let key = self.module_key_by_ns.get(&ns)?;
        match self.module_states.get(key) {
            Some(ModuleEvalState::Failed(err)) => Some(err.clone()),
            _ => None,
        }
    }

    /// Loads a source module through this VM's loader and returns its namespace.
    /// Repeated imports share the module cache. The caller drives microtasks.
    pub fn import_module(&mut self, heap: &mut Heap, spec: &str) -> JsResult<ObjId> {
        heap.check_execution()?;
        let referrer = self.current_module_key().map(str::to_owned);
        self.load_module(heap, spec, referrer.as_deref(), false)
    }

    /// Loads, links, and starts to evaluate the module that `spec` names. Returns its
    /// namespace object. The module can still evaluate asynchronously.
    fn load_module(
        &mut self,
        heap: &mut Heap,
        spec: &str,
        referrer: Option<&str>,
        is_json: bool,
    ) -> JsResult<ObjId> {
        let (key, ns) = self.load_and_link_module(heap, spec, referrer, is_json)?;
        self.evaluate_module_by_key(heap, &key)?;
        Ok(ns)
    }

    /// Validates the `options` argument of `import()` as in ECMA-262 EvaluateImportCall and
    /// returns whether it requests a JSON module. Only the attribute `type: "json"` is
    /// supported; every other shape of `options`, `with` or its attributes is a `TypeError`.
    fn import_options_is_json(&mut self, heap: &mut Heap, opts: JsValue) -> JsResult<bool> {
        if opts.is_undefined() {
            return Ok(false);
        }
        if !opts.is_object_like() {
            return Err(JsError::type_error(
                "The second argument of import() must be an object",
            ));
        }
        let with_key = heap.intern("with");
        let with_val = heap.get_property_invoker(self, opts, with_key)?;
        if with_val.is_undefined() {
            return Ok(false);
        }
        if !with_val.is_object_like() {
            return Err(JsError::type_error(
                "The 'with' option of import() must be an object",
            ));
        }
        let root_mark = heap.temp_roots_mark();
        heap.push_temp_root(with_val);
        let res = (|| -> JsResult<bool> {
            let keys = sje_runtime::builtins::enumerable_own_string_keys(heap, self, with_val)?;
            for &key in &keys {
                heap.push_temp_root(key);
            }
            // Collect every entry, running getters, before validating any of them.
            let mut entries = Vec::with_capacity(keys.len());
            for key in keys {
                let Some(key_id) = key.as_str_id() else {
                    continue;
                };
                let value = heap.get_property_invoker(self, with_val, key_id)?;
                heap.push_temp_root(value);
                entries.push((key_id, value));
            }
            for &(_, value) in &entries {
                if value.as_str_id().is_none() {
                    return Err(JsError::type_error(
                        "Import attribute values must be strings",
                    ));
                }
            }
            let mut is_json = false;
            for (key_id, value) in entries {
                let value_id = value.as_str_id().expect("checked to be a string");
                if heap.get_str(key_id) != "type" || heap.get_str(value_id) != "json" {
                    return Err(JsError::type_error("Unsupported import attribute"));
                }
                is_json = true;
            }
            Ok(is_json)
        })();
        heap.truncate_temp_roots(root_mark);
        res
    }

    /// Settles the promise `pid` of a dynamic import with the outcome of the evaluation of
    /// its module. When the evaluation started, the promise waits for the modules in `keys`
    /// that are evaluating asynchronously, and then fulfills with the namespace object.
    /// As in ECMA-262 ContinueDynamicImport, `pid` settles in a reaction job to the promise
    /// of the evaluation, one job after the evaluation settles.
    fn settle_import(
        &mut self,
        heap: &mut Heap,
        pid: ObjId,
        outcome: JsResult<(ObjId, Vec<String>)>,
    ) {
        let evaluation = heap.alloc_promise();
        heap.attach_promise_reaction(
            evaluation,
            PromiseReaction::Then {
                on_fulfilled: None,
                on_rejected: None,
                target_promise: pid,
            },
        );
        let (namespace, keys) = match outcome {
            Ok(loaded) => loaded,
            Err(err) => {
                let reason = error_to_js_value(heap, err);
                heap.reject_promise(evaluation, reason);
                return;
            }
        };
        let mut awaiting: Vec<String> = Vec::new();
        for key in keys {
            // An evaluated module of a cycle is not complete until the cycle root is
            // (ECMA-262 IsModuleSCCEvaluated), so the import also waits for the cycle roots.
            for module in std::iter::once(key.as_str()).chain(self.cycle_root_chain(&key)) {
                match self.module_states.get(module) {
                    Some(ModuleEvalState::Failed(err)) => {
                        let reason = error_to_js_value(heap, err.clone());
                        heap.reject_promise(evaluation, reason);
                        return;
                    }
                    Some(ModuleEvalState::EvaluatingAsync { .. })
                        if !awaiting.iter().any(|k| k == module) =>
                    {
                        awaiting.push(module.to_owned());
                    }
                    _ => {}
                }
            }
        }
        if awaiting.is_empty() {
            heap.fulfill_promise_direct(evaluation, JsValue::from_obj_id(namespace));
        } else {
            self.import_waits.push(ImportWait {
                promise: evaluation,
                namespace,
                awaiting,
            });
        }
    }

    /// Evaluates the asynchronous dependencies of the linked module `key` for `import.defer()`
    /// (ECMA-262 ContinueDynamicImport with the phase `defer`), and returns the deferred
    /// namespace object of the module with the modules that it evaluated.
    fn evaluate_deferred(&mut self, heap: &mut Heap, key: &str) -> JsResult<(ObjId, Vec<String>)> {
        let mut gathered = Vec::new();
        self.gather_async_deps(key, &mut Vec::new(), &mut gathered);
        for module in &gathered {
            self.evaluate_module_by_key(heap, module)?;
        }
        let ns = self
            .deferred_namespace(heap, key)
            .ok_or_else(|| JsError::error(format!("Unlinked module '{key}'")))?;
        Ok((ns, gathered))
    }

    /// Loads, links, and instantiates the module that `spec` names and its dependencies, and
    /// returns its key and namespace object. Does not evaluate any module.
    fn load_and_link_module(
        &mut self,
        heap: &mut Heap,
        spec: &str,
        referrer: Option<&str>,
        is_json: bool,
    ) -> JsResult<(String, ObjId)> {
        let key = self.resolve_module_key(spec, referrer)?;
        if let Some(&ns) = self.module_cache.get(&key) {
            return Ok((key, ns));
        }
        let mut newly_cached = Vec::new();
        let mut linked = Vec::new();
        let ns =
            match self.link_module_recursive(heap, &key, is_json, &mut linked, &mut newly_cached) {
                Ok(ns) => ns,
                Err(err) => {
                    self.rollback_modules(&newly_cached);
                    return Err(err);
                }
            };
        if let Err(err) = self.check_module_links(&linked) {
            self.rollback_modules(&newly_cached);
            return Err(err);
        }
        self.init_module_namespaces(heap, &newly_cached);
        self.instantiate_modules(heap, &linked, &newly_cached)?;
        Ok((key, ns))
    }

    /// Loads the module that `spec` names for a source phase import, and returns the error of
    /// the import. JavaScript and JSON modules have no source object (ECMA-262 GetModuleSource of
    /// a Source Text Module Record), so the import fails with a `SyntaxError` when the module
    /// loads. The module is not linked or evaluated.
    fn load_module_source(&mut self, spec: &str) -> JsError {
        let key = match self.resolve_module_key(spec, self.current_module_key()) {
            Ok(key) => key,
            Err(err) => return err,
        };
        if !self.module_cache.contains_key(&key) {
            let source = match self.virtual_modules.get(&key) {
                Some(source) => Ok(source),
                None => self.module_loader.load(&key),
            };
            if let Err(err) = source {
                return err;
            }
        }
        JsError::syntax_error(format!(
            "The module '{spec}' has no source representation for a source phase import"
        ))
    }

    fn call_module_proto(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        ns: ObjId,
    ) -> JsResult<JsValue> {
        let entry_depth = self.frames.len();
        self.push_frame(heap, proto_id, None, JsValue::UNDEFINED, &[], None, None)?;
        let top_idx = self.frames.len() - 1;
        self.ensure_top_frame_rare(top_idx).module_exports = Some(ns);
        let result = self.run_loop_outcome(heap, entry_depth);
        if result.is_err() {
            self.unwind_frames_to(entry_depth);
        }
        heap.check_execution()?;
        match result? {
            FrameOutcome::Returned(v) | FrameOutcome::Yielded(v) | FrameOutcome::Awaited(v) => {
                Ok(v)
            }
        }
    }

    /// Appends another compiled module (from `eval()`, `Function()`, or ES modules)
    /// into `self.prepared`, rebasing all string/constant/function indices, and
    /// returns the appended module's entry `proto_id`.
    pub fn append_module(&mut self, module: CompiledModule, heap: &mut Heap) -> u32 {
        let prepared = &self.prepared;
        let at = Placement {
            funcs: prepared.module.functions.len(),
            strs: prepared.str_ids.len(),
            consts: prepared.consts.len(),
            sites: prepared.module.template_sites.len(),
            source: prepared.module.source.len(),
        };
        self.append_module_at(module, heap, at)
    }

    /// Writes `module` into the tables of `self.prepared` from the entries `at`, which are
    /// either unused entries or the end of the tables, and returns its entry `proto_id`.
    fn append_module_at(
        &mut self,
        mut module: CompiledModule,
        heap: &mut Heap,
        at: Placement,
    ) -> u32 {
        let str_off = at.strs as u32;
        let const_off = at.consts as u32;
        let fn_off = at.funcs as u32;
        let site_off = at.sites as u32;

        // Keep the source text only when a function needs it.
        if keeps_source(&module, at.source) {
            let off = at.source as u32;
            for func in &mut module.functions {
                if !func.source.is_empty() {
                    func.source.start += off;
                    func.source.end += off;
                }
            }
            let source = &mut self.prepared.module.source;
            if at.source < source.len() {
                source.replace_range(at.source..at.source + module.source.len(), &module.source);
            } else {
                source.push_str(&module.source);
            }
        } else {
            for func in &mut module.functions {
                func.source = Default::default();
            }
        }

        let new_str_ids: Vec<StrId> = module.strings.iter().map(|s| heap.intern(s)).collect();
        let new_consts: Vec<JsValue> = module
            .constants
            .iter()
            .map(|c| match *c {
                ConstValue::Int(i) => JsValue::from_i32(i),
                ConstValue::Float(f) => JsValue::from_f64(f),
                ConstValue::Str(idx) => JsValue::from_str_id(new_str_ids[idx as usize]),
                ConstValue::Utf16(idx) => intern_utf16_literal(heap, &module.strings[idx as usize]),
                ConstValue::Bool(b) => JsValue::from_bool(b),
                ConstValue::Null => JsValue::NULL,
                ConstValue::Undefined => JsValue::UNDEFINED,
                ConstValue::BigInt(idx) => {
                    let bi = sje_runtime::ops::parse_js_bigint_str(&module.strings[idx as usize])
                        .expect("valid compiled BigInt literal");
                    JsValue::from_bigint_id(heap.alloc_bigint(bi))
                }
            })
            .collect();

        let mut ics = Vec::with_capacity(module.functions.len());
        let mut vm_ics = Vec::with_capacity(module.functions.len());
        let mut func_meta = Vec::with_capacity(module.functions.len());
        for func in &mut module.functions {
            func.name_str += str_off;
            for instr in &mut func.code {
                rebase_instr(instr, str_off, const_off, fn_off, site_off);
            }
            ics.push(vec![ShapeIc::new(); func.ic_count as usize]);
            vm_ics.push(vec![VmIc::Uninit; func.ic_count as usize]);
            func_meta.push(PreparedFuncMeta::from_proto(func));
        }
        for (cooked, raw) in &mut module.template_sites {
            for idx in cooked {
                *idx += str_off;
            }
            for idx in raw {
                *idx += str_off;
            }
        }

        let prepared = &mut self.prepared;
        let funcs_count = module.functions.len();
        let strs_count = new_str_ids.len();
        let sites_count = module.template_sites.len();
        place(&mut prepared.ics, at.funcs, ics);
        place(&mut prepared.vm_ics, at.funcs, vm_ics);
        place(&mut prepared.func_meta, at.funcs, func_meta);
        place(
            &mut prepared.pure_ctor_indices,
            at.funcs,
            std::iter::repeat_n(NO_PURE_CTOR, funcs_count),
        );
        place(
            &mut prepared.known_guard,
            at.funcs,
            (0..funcs_count).map(|_| Cell::new(0)),
        );
        place(&mut prepared.str_ids, at.strs, new_str_ids);
        prepared
            .global_cache
            .resize(prepared.str_ids.len(), GlobalCacheEntry::EMPTY);
        prepared.global_cache[at.strs..at.strs + strs_count].fill(GlobalCacheEntry::EMPTY);
        place(&mut prepared.consts, at.consts, new_consts);
        let length_key = heap.well_known.length;
        let push_key = heap.well_known.push;
        let consts_len = prepared.consts.len();
        let funcs_len = prepared.func_meta.len();
        let packed: Vec<Vec<PackedInstr>> = module
            .functions
            .iter()
            .enumerate()
            .map(|(local_idx, func)| {
                let cur_proto_id = fn_off + local_idx as u32;
                let meta = prepared.func_meta[cur_proto_id as usize];
                lower_function(
                    func,
                    cur_proto_id,
                    meta.is_simple,
                    meta.init_regs,
                    funcs_len,
                    &prepared.str_ids,
                    consts_len,
                    length_key,
                    push_key,
                )
            })
            .collect();
        place(&mut prepared.packed_code, at.funcs, packed);
        place(&mut prepared.module.strings, at.strs, module.strings);
        place(&mut prepared.module.constants, at.consts, module.constants);
        place(&mut prepared.module.functions, at.funcs, module.functions);
        if prepared.pure_ctors_initialized {
            prepared
                .analyze_pure_ctors_in(at.funcs..at.funcs + funcs_count, heap.well_known.proto_key);
        }
        place(
            &mut prepared.template_cache,
            at.sites,
            std::iter::repeat_n(JsValue::EMPTY, sites_count),
        );
        place(
            &mut prepared.module.template_sites,
            at.sites,
            module.template_sites,
        );
        fn_off
    }

    /// Appends the module of `eval`, indirect eval or `Function` code, into unused table
    /// ranges of released eval code when they fit, and returns its entry `proto_id`.
    /// [`Self::maybe_gc`] releases the code again when nothing references it.
    fn append_eval_module(&mut self, module: CompiledModule, heap: &mut Heap) -> u32 {
        // The tables of the module are not heap objects, so a loop that only evaluates code
        // would never reach the collection threshold. Charge their size to the collector.
        let code_len: usize = module.functions.iter().map(|f| f.code.len()).sum();
        heap.charge_gc_growth(
            EVAL_CODE_GC_WEIGHT
                * (code_len * (size_of::<Instr>() + size_of::<PackedInstr>())
                    + module.functions.len() * EVAL_FUNCTION_BYTES
                    + module.strings.iter().map(String::len).sum::<usize>()
                    + module.source.len()),
        );
        let prepared = &self.prepared;
        let free = &mut self.eval_free;
        let source_len = if keeps_source(&module, prepared.module.source.len()) {
            module.source.len()
        } else {
            0
        };
        let at = Placement {
            funcs: free
                .funcs
                .alloc(module.functions.len(), prepared.module.functions.len()),
            strs: free
                .strs
                .alloc(module.strings.len(), prepared.str_ids.len()),
            consts: free
                .consts
                .alloc(module.constants.len(), prepared.consts.len()),
            sites: free.sites.alloc(
                module.template_sites.len(),
                prepared.module.template_sites.len(),
            ),
            source: free.source.alloc(source_len, prepared.module.source.len()),
        };
        let code = EvalCode {
            funcs: eval_range(at.funcs, module.functions.len()),
            strs: eval_range(at.strs, module.strings.len()),
            consts: eval_range(at.consts, module.constants.len()),
            sites: eval_range(at.sites, module.template_sites.len()),
            source: eval_range(at.source, source_len),
        };
        let idx = self
            .eval_code
            .partition_point(|other| other.funcs.start < code.funcs.start);
        self.eval_code.insert(idx, code);
        self.append_module_at(module, heap, at)
    }

    /// Releases the eval code that no closure, generator or running frame references, and
    /// removes the unused ranges at the end of the tables. Call it right after a collection,
    /// which has freed the unreachable closures.
    ///
    /// The instructions of other code hold indices into the tables, so unused ranges in the
    /// middle stay as empty entries until the next eval code reuses them.
    fn release_unused_eval_code(&mut self, heap: &Heap) {
        if self.eval_code.is_empty() {
            return;
        }
        let mut used = vec![false; self.eval_code.len()];
        let eval_code = &self.eval_code;
        let mut mark = |proto_id: u32| {
            let proto_id = proto_id as usize;
            let idx = eval_code.partition_point(|code| code.funcs.end <= proto_id);
            if eval_code
                .get(idx)
                .is_some_and(|code| code.funcs.start <= proto_id)
            {
                used[idx] = true;
            }
        };
        for frame in &self.frames {
            mark(frame.proto_id);
        }
        heap.for_each_live_proto_id(mark);

        let mut used = used.into_iter();
        let free = &mut self.eval_free;
        let prepared = &mut self.prepared;
        self.eval_code.retain(|code| {
            if used.next().unwrap_or(true) {
                return true;
            }
            prepared.clear_eval_code(code);
            free.funcs.add(code.funcs.clone());
            free.strs.add(code.strs.clone());
            free.consts.add(code.consts.clone());
            free.sites.add(code.sites.clone());
            free.source.add(code.source.clone());
            false
        });
        let mut free = core::mem::take(&mut self.eval_free);
        self.prepared.trim_free_tables(&mut free);
        self.eval_free = free;
    }

    /// Sets the referrer for dynamic imports in the prepared script and its callbacks.
    pub fn set_script_referrer(&mut self, referrer: impl Into<String>) {
        self.script_referrer = Some(referrer.into());
    }

    /// Executes the module's top-level entry (`functions[0]`) and returns its completion value.
    pub fn run(&mut self, heap: &mut Heap) -> JsResult<JsValue> {
        let global_this = JsValue::from_obj_id(heap.global_obj);
        let res = self.call_proto(heap, 0, None, global_this, &[], None)?;
        if heap.has_pending_microtask_work() {
            let mark = heap.push_gc_root(res);
            let drained = heap.drain_microtasks(self);
            heap.truncate_gc_roots(mark);
            drained?;
        }
        Ok(res)
    }

    /// Calls the top-level script function `proto_id` by its name: runs the function when
    /// its global binding still holds it, and otherwise calls the current value of the
    /// binding, like a `CallKnown` instruction.
    pub fn call_known_by_name(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if self.prepared.known_function_bound(heap, proto_id) {
            return self.call_proto(heap, proto_id, None, JsValue::UNDEFINED, args, None);
        }
        let name = self.prepared.module.functions[proto_id as usize].name_str;
        let Some(callee) = self.load_global(heap, name)? else {
            let name = heap.get_str(self.prepared.str_ids[name as usize]);
            return Err(JsError::reference_error(format!("{name} is not defined")));
        };
        self.invoke(heap, callee, JsValue::UNDEFINED, args)
    }

    /// Executes a specific compiled function prototype directly.
    pub fn call_proto(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
        construct_obj: Option<ObjId>,
    ) -> JsResult<JsValue> {
        heap.check_execution()?;
        let (is_gen, is_async) = {
            let p = &self.prepared.module.functions[proto_id as usize];
            (p.is_generator, p.is_async)
        };
        if is_gen {
            let generator = self.create_generator_object(
                heap, proto_id, closure_id, this_val, args, is_async, true,
            )?;
            heap.check_execution()?;
            return Ok(JsValue::from_obj_id(generator));
        }
        if is_async {
            return self.start_async_function(heap, proto_id, closure_id, this_val, args);
        }
        let entry_depth = self.frames.len();
        self.push_frame(
            heap,
            proto_id,
            closure_id,
            this_val,
            args,
            None,
            construct_obj,
        )?;
        let result = self.run_loop_outcome(heap, entry_depth);
        if result.is_err() {
            // Unwind any remaining frames belonging to this invocation.
            self.unwind_frames_to(entry_depth);
        }
        heap.check_execution()?;
        match result? {
            FrameOutcome::Returned(v) => Ok(v),
            FrameOutcome::Yielded(v) | FrameOutcome::Awaited(v) => Ok(v),
        }
    }

    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn call_proto_with_new_target(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
        construct_obj: Option<ObjId>,
        new_target: JsValue,
    ) -> JsResult<JsValue> {
        heap.check_execution()?;
        let (is_gen, is_async) = {
            let p = &self.prepared.module.functions[proto_id as usize];
            (p.is_generator, p.is_async)
        };
        if is_gen {
            let generator = self.create_generator_object(
                heap, proto_id, closure_id, this_val, args, is_async, true,
            )?;
            heap.check_execution()?;
            return Ok(JsValue::from_obj_id(generator));
        }
        if is_async {
            return self.start_async_function(heap, proto_id, closure_id, this_val, args);
        }
        let entry_depth = self.frames.len();
        self.push_frame(
            heap,
            proto_id,
            closure_id,
            this_val,
            args,
            None,
            construct_obj,
        )?;
        let top = self.frames.len() - 1;
        self.ensure_top_frame_rare(top).new_target = new_target;
        let result = self.run_loop_outcome(heap, entry_depth);
        if result.is_err() {
            // Unwind any remaining frames belonging to this invocation.
            self.unwind_frames_to(entry_depth);
        }
        heap.check_execution()?;
        match result? {
            FrameOutcome::Returned(v) => Ok(v),
            FrameOutcome::Yielded(v) | FrameOutcome::Awaited(v) => Ok(v),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_generator_object(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
        is_async: bool,
        is_generator: bool,
    ) -> JsResult<ObjId> {
        let proto = &self.prepared.module.functions[proto_id as usize];
        let mut regs = vec![JsValue::UNDEFINED; proto.num_regs as usize];
        let arity = proto.arity as usize;
        let copy_n = args.len().min(arity);
        if copy_n > 0 {
            regs[..copy_n].copy_from_slice(&args[..copy_n]);
        }
        if proto.has_rest {
            let rest = if args.len() > arity {
                args[arity..].to_vec()
            } else {
                Vec::new()
            };
            let arr_id = heap.alloc_array(rest);
            regs[arity] = JsValue::from_arr_id(arr_id);
        }
        let mut local_cells = SmallVec::new();
        if proto.num_local_cells > 0 {
            for _ in 0..proto.num_local_cells {
                local_cells.push(heap.alloc_upvalue(JsValue::UNDEFINED));
            }
            for &(param_reg, cell_slot) in &proto.captured_params {
                let val = regs[param_reg as usize];
                heap.set_upvalue(local_cells[cell_slot as usize], val);
            }
        }
        let arguments_obj = if proto.uses_arguments {
            Some(alloc_arguments_obj(
                heap,
                proto,
                self.arguments_callee(heap, proto, closure_id),
                args,
                &local_cells,
            ))
        } else {
            None
        };
        let state = GeneratorState {
            proto_id,
            closure_id,
            this_val,
            regs,
            pc: 0,
            local_cells,
            arguments_obj,
            status: GeneratorStatus::SuspendedStart,
            is_async,
            is_generator,
            yield_dst: 0,
            pending_promise: None,
            async_queue: VecDeque::new(),
            awaiting_return_resume: false,
        };
        let obj_proto = if is_generator {
            if is_async {
                Some(heap.protos.async_generator_proto)
            } else {
                Some(heap.protos.generator_proto)
            }
        } else {
            None
        };
        let gen_obj = heap.alloc_exotic_object(obj_proto, ExoticObject::Generator(Box::new(state)));
        if is_generator {
            self.run_generator_prologue(heap, gen_obj, proto_id)?;
            // OrdinaryCreateFromConstructor(F, "%GeneratorPrototype%") runs after the
            // parameters are bound, so it reads `F.prototype` now. Objects can inherit only
            // from ordinary objects, so any other value keeps the default prototype.
            if let Some(fid) = closure_id
                && heap.get_closure(fid).has_prototype
                && heap.get_closure(fid).prototype_value.is_none()
            {
                let proto = heap.closure_prototype(fid);
                heap.init_object_prototype(gen_obj, Some(proto));
            }
        }
        Ok(gen_obj)
    }

    /// Binds the parameters of a new generator and leaves it in the suspended-start state.
    ///
    /// The compiler ends the parameter binding of a generator function with its first
    /// `Yield`. Errors from the binding are thrown to the caller of the generator function.
    fn run_generator_prologue(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        proto_id: u32,
    ) -> JsResult<()> {
        let code = &self.prepared.module.functions[proto_id as usize].code;
        if matches!(code.first(), Some(Instr::Yield { .. })) {
            // Nothing to bind: start the body after the marker.
            if let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj) {
                g.pc = 1;
            }
            return Ok(());
        }
        let entry_depth = self.frames.len();
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        let outcome = match self.push_suspended_gen_frame(heap, gen_obj, None) {
            Ok(_) => self.run_loop_outcome(heap, entry_depth),
            Err(e) => Err(e),
        };
        self.temp_roots.truncate(root_len);
        match outcome {
            Ok(FrameOutcome::Yielded(_)) => {
                if let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj) {
                    g.status = GeneratorStatus::SuspendedStart;
                }
                Ok(())
            }
            Ok(FrameOutcome::Returned(_) | FrameOutcome::Awaited(_)) => {
                Self::mark_gen_completed(heap, gen_obj);
                Ok(())
            }
            Err(e) => {
                self.unwind_frames_to(entry_depth);
                Self::mark_gen_completed(heap, gen_obj);
                Err(e)
            }
        }
    }

    fn start_async_function(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        let gen_obj =
            self.create_generator_object(heap, proto_id, closure_id, this_val, args, true, false)?;
        let result_promise = heap.alloc_promise();
        Self::set_gen_pending_promise(heap, gen_obj, Some(result_promise));
        self.drive_async_frame(heap, gen_obj, result_promise, None)?;
        heap.check_execution()?;
        Ok(JsValue::from_obj_id(result_promise))
    }

    fn push_suspended_gen_frame(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        resume_val: Option<(JsValue, bool)>,
    ) -> JsResult<Option<JsError>> {
        heap.before_push_frame(self.frames.len())?;
        let (
            proto_id,
            closure_id,
            this_val,
            mut regs,
            pc,
            local_cells,
            arguments_obj,
            yield_dst,
            was_yield,
        ) = {
            let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj) else {
                return Err(JsError::type_error("Incompatible generator receiver"));
            };
            let was_yield = matches!(
                g.status,
                GeneratorStatus::SuspendedYield | GeneratorStatus::SuspendedAwait
            );
            g.status = GeneratorStatus::Executing;
            (
                g.proto_id,
                g.closure_id,
                g.this_val,
                std::mem::take(&mut g.regs),
                g.pc,
                std::mem::take(&mut g.local_cells),
                g.arguments_obj,
                g.yield_dst,
                was_yield,
            )
        };
        let mut injected_err = None;
        if was_yield && let Some((val, is_throw)) = resume_val {
            if is_throw {
                injected_err = Some(JsError::Thrown(val));
            } else if (yield_dst as usize) < regs.len() {
                regs[yield_dst as usize] = val;
            }
        }
        let base = self.regs_top;
        let new_top = base + regs.len();
        ensure_regs_len(&mut self.regs, new_top);
        self.regs[base..new_top].copy_from_slice(&regs);
        self.regs_top = new_top;
        let module_exports = closure_id.and_then(|cid| heap.get_closure(cid).module_exports);
        assert!(self.rare_frames.len() < NONE_U16 as usize);
        let rare_idx = self.rare_frames.len() as u16;
        self.rare_frames.push(FrameRareData {
            local_cells,
            construct_val: JsValue::UNDEFINED,
            new_target: JsValue::UNDEFINED,
            arguments_obj,
            active_gen: Some(gen_obj),
            module_exports,
        });
        self.frames.push(CallFrame {
            proto_id,
            closure_id: closure_id.map_or(NONE_U32, |id| id.0),
            base: base as u32,
            pc: pc as u32,
            ret_dst: NONE_U16,
            construct_obj: NONE_U32,
            rare_idx,
            this_val,
        });
        Ok(injected_err)
    }

    fn find_return_handler(&self, heap: &Heap, gen_obj: ObjId) -> Option<(usize, u16)> {
        let (proto_id, pc) = match heap.get_object(gen_obj).exotic() {
            Some(ExoticObject::Generator(g)) => (g.proto_id as usize, g.pc),
            _ => return None,
        };
        let handlers = &self.prepared.module.functions[proto_id].return_handlers;
        if handlers.is_empty() {
            return None;
        }
        let fault_pc = pc.saturating_sub(1) as u32;
        handlers
            .iter()
            .find(|h| fault_pc >= h.try_start && fault_pc < h.try_end)
            .map(|h| (h.handler_pc as usize, h.ret_reg))
    }

    fn push_suspended_gen_return_frame(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        val: JsValue,
        handler_pc: usize,
        ret_reg: u16,
    ) -> JsResult<()> {
        heap.before_push_frame(self.frames.len())?;
        let (proto_id, closure_id, this_val, mut regs, local_cells, arguments_obj) = {
            let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj) else {
                return Err(JsError::type_error("Incompatible generator receiver"));
            };
            g.status = GeneratorStatus::Executing;
            (
                g.proto_id,
                g.closure_id,
                g.this_val,
                std::mem::take(&mut g.regs),
                std::mem::take(&mut g.local_cells),
                g.arguments_obj,
            )
        };
        if (ret_reg as usize) < regs.len() {
            regs[ret_reg as usize] = val;
        }
        let base = self.regs_top;
        let new_top = base + regs.len();
        ensure_regs_len(&mut self.regs, new_top);
        self.regs[base..new_top].copy_from_slice(&regs);
        self.regs_top = new_top;
        let module_exports = closure_id.and_then(|cid| heap.get_closure(cid).module_exports);
        assert!(self.rare_frames.len() < NONE_U16 as usize);
        let rare_idx = self.rare_frames.len() as u16;
        self.rare_frames.push(FrameRareData {
            local_cells,
            construct_val: JsValue::UNDEFINED,
            new_target: JsValue::UNDEFINED,
            arguments_obj,
            active_gen: Some(gen_obj),
            module_exports,
        });
        self.frames.push(CallFrame {
            proto_id,
            closure_id: closure_id.map_or(NONE_U32, |id| id.0),
            base: base as u32,
            pc: handler_pc as u32,
            ret_dst: NONE_U16,
            construct_obj: NONE_U32,
            rare_idx,
            this_val,
        });
        Ok(())
    }

    fn set_gen_pending_promise(heap: &mut Heap, gen_obj: ObjId, promise: Option<ObjId>) {
        if let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj) {
            g.pending_promise = promise;
        }
    }

    fn mark_gen_completed(heap: &mut Heap, gen_obj: ObjId) {
        if let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj) {
            g.status = GeneratorStatus::Completed;
            g.regs.clear();
            g.local_cells.clear();
            g.pending_promise = None;
            g.awaiting_return_resume = false;
        }
    }

    fn drive_async_frame(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        result_promise: ObjId,
        resume_val: Option<(JsValue, bool)>,
    ) -> JsResult<()> {
        Self::set_gen_pending_promise(heap, gen_obj, Some(result_promise));
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        self.temp_roots.push(result_promise);
        let res = self.drive_async_frame_inner(heap, gen_obj, result_promise, resume_val);
        self.temp_roots.truncate(root_len);
        res
    }

    fn drive_async_frame_inner(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        result_promise: ObjId,
        resume_val: Option<(JsValue, bool)>,
    ) -> JsResult<()> {
        let entry_depth = self.frames.len();
        let injected = self.push_suspended_gen_frame(heap, gen_obj, resume_val)?;
        let outcome = if let Some(err) = injected {
            if self.handle_exception(heap, &err, entry_depth) {
                self.run_loop_outcome(heap, entry_depth)
            } else {
                self.unwind_frames_to(entry_depth);
                Err(err)
            }
        } else {
            self.run_loop_outcome(heap, entry_depth)
        };
        match outcome {
            Ok(FrameOutcome::Returned(v)) => {
                Self::mark_gen_completed(heap, gen_obj);
                heap.resolve_promise(self, result_promise, v)?;
            }
            Ok(FrameOutcome::Awaited(v)) => {
                let awaited_p = heap.promise_resolve_value(self, v)?;
                heap.attach_promise_reaction(
                    awaited_p,
                    PromiseReaction::ResumeAsync {
                        gen_obj,
                        promise_id: result_promise,
                    },
                );
            }
            Ok(FrameOutcome::Yielded(v)) => {
                // Async generator yielded a value while resolving a pending `.next()` promise.
                Self::set_gen_pending_promise(heap, gen_obj, None);
                let iter_res = make_iter_result(heap, v, false);
                heap.resolve_promise(self, result_promise, iter_res)?;
            }
            Err(e) => {
                self.unwind_frames_to(entry_depth);
                Self::mark_gen_completed(heap, gen_obj);
                heap.check_execution()?;
                let ev = error_to_js_value(heap, e);
                heap.reject_promise(result_promise, ev);
            }
        }
        Ok(())
    }

    fn pop_async_gen_request(heap: &mut Heap, gen_obj: ObjId) -> Option<AsyncGenRequest> {
        if let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj) {
            g.async_queue.pop_front()
        } else {
            None
        }
    }

    fn step_async_gen(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        is_throw: bool,
    ) -> JsResult<()> {
        Self::set_gen_pending_promise(heap, gen_obj, Some(promise_id));
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        self.temp_roots.push(promise_id);
        let res = self.resume_async_gen_inner(heap, gen_obj, promise_id, val, is_throw);
        self.temp_roots.truncate(root_len);
        res
    }

    fn step_async_gen_return(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        handler_pc: usize,
        ret_reg: u16,
    ) -> JsResult<()> {
        Self::set_gen_pending_promise(heap, gen_obj, Some(promise_id));
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        self.temp_roots.push(promise_id);
        let entry_depth = self.frames.len();
        let res = (|| -> JsResult<()> {
            self.push_suspended_gen_return_frame(heap, gen_obj, val, handler_pc, ret_reg)?;
            let outcome = self.run_loop_outcome(heap, entry_depth);
            self.finish_async_gen_outcome(heap, gen_obj, promise_id, entry_depth, outcome)
        })();
        self.temp_roots.truncate(root_len);
        res
    }

    fn resume_async_gen_inner(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        is_throw: bool,
    ) -> JsResult<()> {
        let entry_depth = self.frames.len();
        let injected = self.push_suspended_gen_frame(heap, gen_obj, Some((val, is_throw)))?;
        let outcome = if let Some(err) = injected {
            if self.handle_exception(heap, &err, entry_depth) {
                self.run_loop_outcome(heap, entry_depth)
            } else {
                self.unwind_frames_to(entry_depth);
                Err(err)
            }
        } else {
            self.run_loop_outcome(heap, entry_depth)
        };
        self.finish_async_gen_outcome(heap, gen_obj, promise_id, entry_depth, outcome)
    }

    fn finish_async_gen_outcome(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        entry_depth: usize,
        outcome: JsResult<FrameOutcome>,
    ) -> JsResult<()> {
        match outcome {
            Ok(FrameOutcome::Yielded(v)) => {
                Self::pop_async_gen_request(heap, gen_obj);
                Self::set_gen_pending_promise(heap, gen_obj, None);
                let iter_res = make_iter_result(heap, v, false);
                heap.resolve_promise(self, promise_id, iter_res)?;
            }
            Ok(FrameOutcome::Returned(v)) => {
                Self::pop_async_gen_request(heap, gen_obj);
                Self::mark_gen_completed(heap, gen_obj);
                let iter_res = make_iter_result(heap, v, true);
                heap.resolve_promise(self, promise_id, iter_res)?;
            }
            Ok(FrameOutcome::Awaited(v)) => {
                let awaited_p = heap.promise_resolve_value(self, v)?;
                heap.attach_promise_reaction(
                    awaited_p,
                    PromiseReaction::ResumeAsync {
                        gen_obj,
                        promise_id,
                    },
                );
            }
            Err(e) => {
                self.unwind_frames_to(entry_depth);
                Self::pop_async_gen_request(heap, gen_obj);
                Self::mark_gen_completed(heap, gen_obj);
                heap.check_execution()?;
                let ev = error_to_js_value(heap, e);
                heap.reject_promise(promise_id, ev);
            }
        }
        Ok(())
    }

    fn await_async_gen_return(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
    ) -> JsResult<()> {
        if let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj) {
            g.status = GeneratorStatus::SuspendedAwait;
            g.pending_promise = Some(promise_id);
        }
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        self.temp_roots.push(promise_id);
        let awaited_res = heap.promise_resolve_value(self, val);
        self.temp_roots.truncate(root_len);
        let awaited_p = awaited_res?;
        heap.attach_promise_reaction(
            awaited_p,
            PromiseReaction::AsyncGenReturn {
                gen_obj,
                promise_id,
            },
        );
        Ok(())
    }

    fn drain_async_gen_queue(&mut self, heap: &mut Heap, gen_obj: ObjId) -> JsResult<()> {
        loop {
            let (status, req) = match heap.get_object(gen_obj).exotic() {
                Some(ExoticObject::Generator(g)) if g.is_async && g.is_generator => {
                    (g.status, g.async_queue.front().copied())
                }
                _ => break,
            };
            let Some(req) = req else {
                break;
            };
            match status {
                GeneratorStatus::Executing | GeneratorStatus::SuspendedAwait => break,
                GeneratorStatus::Completed => match req.kind {
                    GeneratorResumeKind::Next => {
                        Self::pop_async_gen_request(heap, gen_obj);
                        let r = make_iter_result(heap, JsValue::UNDEFINED, true);
                        heap.fulfill_promise_direct(req.promise_id, r);
                    }
                    GeneratorResumeKind::Return => {
                        self.await_async_gen_return(heap, gen_obj, req.promise_id, req.val)?;
                    }
                    GeneratorResumeKind::Throw => {
                        Self::pop_async_gen_request(heap, gen_obj);
                        heap.reject_promise(req.promise_id, req.val);
                    }
                },
                GeneratorStatus::SuspendedStart => match req.kind {
                    GeneratorResumeKind::Return => {
                        Self::mark_gen_completed(heap, gen_obj);
                        self.await_async_gen_return(heap, gen_obj, req.promise_id, req.val)?;
                    }
                    GeneratorResumeKind::Throw => {
                        Self::pop_async_gen_request(heap, gen_obj);
                        Self::mark_gen_completed(heap, gen_obj);
                        heap.reject_promise(req.promise_id, req.val);
                    }
                    GeneratorResumeKind::Next => {
                        self.step_async_gen(heap, gen_obj, req.promise_id, req.val, false)?;
                    }
                },
                GeneratorStatus::SuspendedYield => {
                    if req.kind == GeneratorResumeKind::Return {
                        if self.find_return_handler(heap, gen_obj).is_some() {
                            if let Some(ExoticObject::Generator(g)) =
                                heap.get_object_exotic_mut(gen_obj)
                            {
                                g.awaiting_return_resume = true;
                            }
                        } else {
                            Self::mark_gen_completed(heap, gen_obj);
                        }
                        self.await_async_gen_return(heap, gen_obj, req.promise_id, req.val)?;
                    } else {
                        let is_throw = req.kind == GeneratorResumeKind::Throw;
                        self.step_async_gen(heap, gen_obj, req.promise_id, req.val, is_throw)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_frame(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
        ret_dst: Option<usize>,
        construct_obj: Option<ObjId>,
    ) -> JsResult<()> {
        heap.before_push_frame(self.frames.len())?;
        if self.frames.len() >= MAX_CALL_DEPTH {
            cold_path();
            return Err(JsError::range_error("Maximum call stack size exceeded"));
        }
        let ret_dst_rel = match ret_dst {
            Some(dst) => {
                assert!(dst < self.regs.len());
                let caller_base = self.frames.last().expect("caller frame").base as usize;
                let rel = dst - caller_base;
                assert!(rel < NONE_U16 as usize);
                rel as u16
            }
            None => NONE_U16,
        };
        let proto = &self.prepared.module.functions[proto_id as usize];
        let base = self.regs_top;
        let num_regs = proto.num_regs as usize;
        let new_top = base + num_regs;
        ensure_regs_len(&mut self.regs, new_top);
        self.regs[base..new_top].fill(JsValue::UNDEFINED);
        self.regs_top = new_top;

        let arity = proto.arity as usize;
        let copy_n = args.len().min(arity);
        if copy_n > 0 {
            self.regs[base..base + copy_n].copy_from_slice(&args[..copy_n]);
        }
        if proto.has_rest {
            let rest = if args.len() > arity {
                args[arity..].to_vec()
            } else {
                Vec::new()
            };
            let arr_id = heap.alloc_array(rest);
            self.regs[base + arity] = JsValue::from_arr_id(arr_id);
        }

        let module_exports = closure_id.and_then(|cid| heap.get_closure(cid).module_exports);
        let rare_idx =
            if proto.num_local_cells > 0 || proto.uses_arguments || module_exports.is_some() {
                let mut local_cells = SmallVec::new();
                if proto.num_local_cells > 0 {
                    for _ in 0..proto.num_local_cells {
                        local_cells.push(heap.alloc_upvalue(JsValue::UNDEFINED));
                    }
                    for &(param_reg, cell_slot) in &proto.captured_params {
                        let val = self.regs[base + param_reg as usize];
                        heap.set_upvalue(local_cells[cell_slot as usize], val);
                    }
                }
                let arguments_obj = if proto.uses_arguments {
                    Some(alloc_arguments_obj(
                        heap,
                        proto,
                        self.arguments_callee(heap, proto, closure_id),
                        args,
                        &local_cells,
                    ))
                } else {
                    None
                };
                assert!(self.rare_frames.len() < NONE_U16 as usize);
                let idx = self.rare_frames.len() as u16;
                self.rare_frames.push(FrameRareData {
                    local_cells,
                    construct_val: JsValue::UNDEFINED,
                    new_target: JsValue::UNDEFINED,
                    arguments_obj,
                    active_gen: None,
                    module_exports,
                });
                idx
            } else {
                NONE_U16
            };

        self.frames.push(CallFrame {
            proto_id,
            closure_id: closure_id.map_or(NONE_U32, |id| id.0),
            base: base as u32,
            pc: 0,
            ret_dst: ret_dst_rel,
            construct_obj: construct_obj.map_or(NONE_U32, |id| id.0),
            rare_idx,
            this_val,
        });
        Ok(())
    }

    /// Returns the function object of a call of the function `proto` with the closure
    /// `closure_id`, for the `callee` property of its mapped arguments object. A
    /// `CallKnown` call has no closure: its function is a top-level function declaration
    /// of a script that is never reassigned, so the global binding of its name holds it.
    fn arguments_callee(
        &self,
        heap: &Heap,
        proto: &FunctionProto,
        closure_id: Option<FuncId>,
    ) -> JsValue {
        if let Some(cid) = closure_id {
            return JsValue::from_func_id(cid);
        }
        if !proto.mapped_arguments {
            return JsValue::UNDEFINED;
        }
        let name = self.prepared.str_ids[proto.name_str as usize];
        heap.get_global(name).unwrap_or(JsValue::UNDEFINED)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn alloc_frame_rare_data(
        &self,
        heap: &mut Heap,
        proto_id: u32,
        base: usize,
        closure_id: Option<FuncId>,
        caller_args_start: usize,
        argc: usize,
        module_exports: Option<ObjId>,
    ) -> FrameRareData {
        let proto = &self.prepared.module.functions[proto_id as usize];
        let mut local_cells = SmallVec::new();
        if proto.num_local_cells > 0 {
            for _ in 0..proto.num_local_cells {
                local_cells.push(heap.alloc_upvalue(JsValue::UNDEFINED));
            }
            for &(param_reg, cell_slot) in &proto.captured_params {
                let val = self.regs[base + param_reg as usize];
                heap.set_upvalue(local_cells[cell_slot as usize], val);
            }
        }
        let arguments_obj = if proto.uses_arguments {
            let arg_slice: SmallVec<[JsValue; 8]> = self.regs
                [caller_args_start..caller_args_start + argc]
                .iter()
                .copied()
                .collect();
            Some(alloc_arguments_obj(
                heap,
                proto,
                self.arguments_callee(heap, proto, closure_id),
                &arg_slice,
                &local_cells,
            ))
        } else {
            None
        };
        FrameRareData {
            local_cells,
            construct_val: JsValue::UNDEFINED,
            new_target: JsValue::UNDEFINED,
            arguments_obj,
            active_gen: None,
            module_exports,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_frame_from_regs(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        caller_args_start: usize,
        argc: usize,
        ret_dst: Option<usize>,
        construct_obj: Option<ObjId>,
        module_exports: Option<ObjId>,
    ) -> JsResult<()> {
        heap.before_push_frame(self.frames.len())?;
        if self.frames.len() >= MAX_CALL_DEPTH {
            cold_path();
            return Err(JsError::range_error("Maximum call stack size exceeded"));
        }
        self.sync_gc_epoch(heap);
        let meta = self.prepared.func_meta[proto_id as usize];
        let num_regs = meta.num_regs as usize;
        let arity = meta.arity as usize;
        let copy_n = argc.min(arity).min(num_regs);
        if copy_n > 0 {
            assert!(caller_args_start + copy_n <= self.regs_top);
        }
        let ret_dst_rel = match ret_dst {
            Some(dst) => {
                assert!(dst < self.regs.len());
                let caller_base = self.frames.last().expect("caller frame").base as usize;
                let rel = dst - caller_base;
                assert!(rel < NONE_U16 as usize);
                rel as u16
            }
            None => NONE_U16,
        };
        let (base, _) = push_simple_regs(
            &mut self.regs,
            &mut self.regs_top,
            caller_args_start,
            copy_n,
            num_regs,
            meta.init_regs as usize,
        );

        let rare_idx = if meta.is_simple && module_exports.is_none() {
            NONE_U16
        } else {
            cold_path();
            let proto = &self.prepared.module.functions[proto_id as usize];
            if proto.has_rest {
                let rest = if argc > arity {
                    self.regs[caller_args_start + arity..caller_args_start + argc].to_vec()
                } else {
                    Vec::new()
                };
                let arr_id = heap.alloc_array(rest);
                self.regs[base + arity] = JsValue::from_arr_id(arr_id);
            }
            if proto.num_local_cells > 0 || proto.uses_arguments || module_exports.is_some() {
                let rare = self.alloc_frame_rare_data(
                    heap,
                    proto_id,
                    base,
                    closure_id,
                    caller_args_start,
                    argc,
                    module_exports,
                );
                assert!(self.rare_frames.len() < NONE_U16 as usize);
                let idx = self.rare_frames.len() as u16;
                self.rare_frames.push(rare);
                idx
            } else {
                NONE_U16
            }
        };

        self.frames.push(CallFrame {
            proto_id,
            closure_id: closure_id.map_or(NONE_U32, |id| id.0),
            base: base as u32,
            pc: 0,
            ret_dst: ret_dst_rel,
            construct_obj: construct_obj.map_or(NONE_U32, |id| id.0),
            rare_idx,
            this_val,
        });
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_or_call_closure_from_regs(
        &mut self,
        heap: &mut Heap,
        fid: FuncId,
        proto_id: u32,
        effective_this: JsValue,
        module_exports: Option<ObjId>,
        args_start: usize,
        argc: usize,
        dst_idx: usize,
        construct_obj: Option<ObjId>,
    ) -> JsResult<()> {
        let meta = self.prepared.func_meta[proto_id as usize];
        if !meta.is_simple {
            let p = &self.prepared.module.functions[proto_id as usize];
            if p.is_generator || p.is_async {
                let args: SmallVec<[JsValue; 8]> = self.regs[args_start..args_start + argc]
                    .iter()
                    .copied()
                    .collect();
                let res = self.call_proto(
                    heap,
                    proto_id,
                    Some(fid),
                    effective_this,
                    &args,
                    construct_obj,
                )?;
                self.regs[dst_idx] = res;
                return Ok(());
            }
        }
        self.push_frame_from_regs(
            heap,
            proto_id,
            Some(fid),
            effective_this,
            args_start,
            argc,
            Some(dst_idx),
            construct_obj,
            module_exports,
        )
    }

    #[cold]
    #[inline(never)]
    fn finish_return_orig(
        &mut self,
        heap: &Heap,
        mut ret_val: JsValue,
        min_depth: usize,
    ) -> JsResult<Option<FrameOutcome>> {
        let (finished, rare) = self.pop_frame_with_rare();
        self.regs_top = finished.base as usize;
        if let Some(rare) = rare {
            if !rare.new_target.is_undefined()
                && finished
                    .closure_id()
                    .is_some_and(|cid| heap.get_closure(cid).is_derived)
            {
                if !ret_val.is_object_like() {
                    if !ret_val.is_undefined() {
                        return Err(JsError::type_error(
                            "Derived constructors may only return object or undefined",
                        ));
                    }
                    if rare.construct_val.is_undefined() {
                        return Err(JsError::reference_error(
                            "Must call super constructor in derived class before returning from derived constructor",
                        ));
                    }
                    ret_val = rare.construct_val;
                }
            } else if !rare.construct_val.is_undefined() && !ret_val.is_object_like() {
                ret_val = rare.construct_val;
            } else if finished.construct_obj != NONE_U32 && !ret_val.is_object_like() {
                ret_val = JsValue::from_obj_id(ObjId(finished.construct_obj));
            }
        } else if finished.construct_obj != NONE_U32 && !ret_val.is_object_like() {
            ret_val = JsValue::from_obj_id(ObjId(finished.construct_obj));
        }
        if self.frames.len() <= min_depth {
            return Ok(Some(FrameOutcome::Returned(ret_val)));
        }
        if finished.ret_dst != NONE_U16 {
            let caller_base = self.frames[self.frames.len() - 1].base as usize;
            self.regs[caller_base + finished.ret_dst as usize] = ret_val;
        }
        Ok(None)
    }

    #[inline(never)]
    fn exec_call_method_at(
        &mut self,
        heap: &mut Heap,
        proto_id: usize,
        base: usize,
        orig_pc: u32,
    ) -> JsResult<()> {
        let packed = self.prepared.packed_code[proto_id][orig_pc as usize];
        if packed.op() == OP_CALL_METHOD {
            let dst = packed.a() as u16;
            let obj = packed.b() as usize;
            let args_start = packed.c() as usize;
            let d = packed.d();
            let argc = (d >> 16) as usize;
            let ic = (d & 0xffff) as usize;
            let recv = self.regs[base + obj];
            if let Some(oid) = recv.as_obj_id()
                && let Some(method_val) =
                    self.prepared.vm_ics[proto_id][ic].get_prop_fast(heap, oid)
            {
                if let Some(fid) = method_val.as_func_id() {
                    let cl = heap.get_closure(fid);
                    let target_proto = cl.proto_id;
                    let meta = self.prepared.func_meta[target_proto as usize];
                    let next_frame = self.frames.len();
                    if !heap.has_execution_limits()
                        && meta.is_simple
                        && cl.module_exports.is_none()
                        && !cl.is_class_constructor
                        && next_frame < self.frames.capacity().min(MAX_CALL_DEPTH)
                    {
                        debug_assert_eq!(self.last_gc_collections, heap.gc_collections);
                        let effective_this = cl.bound_this.unwrap_or(recv);
                        let caller_args_start = base + args_start;
                        let copy_n = argc.min(meta.arity as usize);
                        let (new_base, _) = push_simple_regs(
                            &mut self.regs,
                            &mut self.regs_top,
                            caller_args_start,
                            copy_n,
                            meta.num_regs as usize,
                            meta.init_regs as usize,
                        );
                        // SAFETY: `next_frame == self.frames.len() < self.frames.capacity()`.
                        unsafe {
                            self.frames.as_mut_ptr().add(next_frame).write(CallFrame {
                                proto_id: target_proto,
                                closure_id: fid.0,
                                base: new_base as u32,
                                pc: 0,
                                ret_dst: dst,
                                construct_obj: NONE_U32,
                                rare_idx: NONE_U16,
                                this_val: effective_this,
                            });
                            self.frames.set_len(next_frame + 1);
                        }
                        return Ok(());
                    }
                }
                return self.dispatch_call_from_regs(
                    heap,
                    method_val,
                    recv,
                    base + args_start,
                    argc,
                    base + dst as usize,
                    None,
                );
            }
        }
        self.exec_call_method_miss(heap, proto_id, base, orig_pc)
    }

    #[inline(never)]
    fn exec_call_method_miss(
        &mut self,
        heap: &mut Heap,
        proto_id: usize,
        base: usize,
        orig_pc: u32,
    ) -> JsResult<()> {
        let Instr::CallMethod {
            dst,
            obj,
            key,
            args_start,
            argc,
            ic,
        } = self.prepared.module.functions[proto_id].code[orig_pc as usize]
        else {
            unreachable!("CallMethod exit must correspond to Instr::CallMethod");
        };
        self.exec_call_method(heap, proto_id, base, dst, obj, key, args_start, argc, ic)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_call_method(
        &mut self,
        heap: &mut Heap,
        proto_id: usize,
        base: usize,
        dst: u16,
        obj: u16,
        key: u32,
        args_start: u16,
        argc: u16,
        ic: u32,
    ) -> JsResult<()> {
        let recv = self.regs[base + obj as usize];
        let method_res = if let Some(oid) = recv.as_obj_id() {
            let ic_idx = ic as usize;
            if let Some(val) = self.prepared.vm_ics[proto_id][ic_idx].get_prop_fast(heap, oid) {
                Ok(val)
            } else {
                let key_id = self.prepared.str_ids[key as usize];
                let mut ic_val = ShapeIc::new();
                let r = heap.get_property_ic_invoker(self, recv, key_id, &mut ic_val);
                if r.is_ok() {
                    self.prepared.vm_ics[proto_id][ic_idx].update_read(heap, oid, key_id, &ic_val);
                }
                r
            }
        } else {
            let key_id = self.prepared.str_ids[key as usize];
            heap.get_prop_key_invoker(self, recv, PropKey::Str(key_id))
        };
        let method_val = method_res?;
        self.dispatch_call_from_regs(
            heap,
            method_val,
            recv,
            base + args_start as usize,
            argc as usize,
            base + dst as usize,
            None,
        )
    }

    #[inline(never)]
    fn exec_construct(
        &mut self,
        heap: &mut Heap,
        base: usize,
        dst: u16,
        callee: u16,
        args_start: u16,
        argc: u16,
    ) -> JsResult<()> {
        let callee_val = self.regs[base + callee as usize];
        let Some(fid) = callee_val.as_func_id() else {
            return self.exec_construct_slow(heap, base, dst, callee_val, args_start, argc);
        };
        let (target_proto, proto_obj_opt, can_pure) = {
            let cl = heap.get_closure(fid);
            if !cl.is_constructor {
                cold_path();
                return Err(JsError::type_error("Target is not a constructor"));
            }
            let can_pure = !heap.has_execution_limits()
                && !cl.is_arrow
                && !cl.is_derived
                && cl.field_init.is_none()
                && cl.bound_this.is_none()
                && cl.module_exports.is_none()
                && cl.upvalues.is_empty()
                && cl.prototype_value.is_none();
            (cl.proto_id, cl.prototype, can_pure)
        };
        if can_pure {
            if !self.prepared.pure_ctors_initialized {
                cold_path();
                self.prepared.init_pure_ctors(heap.well_known.proto_key);
            }
            let ctor_idx = self.prepared.pure_ctor_indices[target_proto as usize];
            if ctor_idx != NO_PURE_CTOR {
                let fast = &mut self.prepared.pure_ctors[ctor_idx as usize];
                let cached = if let Some(proto_obj) = proto_obj_opt
                    && fast.proto_set_version == heap.proto_set_version
                    && fast.expected_proto == proto_obj
                {
                    Some((proto_obj, fast.final_shape_id))
                } else {
                    fast.prepare_cache_slow(heap, fid)
                };
                if let Some((proto_obj, final_shape_id)) = cached {
                    let args_base = base + args_start as usize;
                    let args = &self.regs[args_base..args_base + argc as usize];
                    let inst = fast.alloc_instance_no_limits(heap, proto_obj, final_shape_id, args);
                    self.regs[base + dst as usize] = JsValue::from_obj_id(inst);
                    return Ok(());
                }
            }
        }
        self.exec_construct_closure_general(heap, fid, callee_val, base, dst, args_start, argc)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn exec_construct_closure_general(
        &mut self,
        heap: &mut Heap,
        fid: FuncId,
        callee_val: JsValue,
        base: usize,
        dst: u16,
        args_start: u16,
        argc: u16,
    ) -> JsResult<()> {
        let (
            proto_obj_opt,
            target_proto,
            bound_this,
            has_super,
            field_init,
            module_exports,
            has_prototype_value,
        ) = {
            let cl = heap.get_closure(fid);
            (
                cl.prototype,
                cl.proto_id,
                cl.bound_this,
                cl.is_derived,
                cl.field_init,
                cl.module_exports,
                cl.prototype_value.is_some(),
            )
        };
        if has_super {
            let call_args: SmallVec<[JsValue; 8]> = self.regs
                [base + args_start as usize..base + args_start as usize + argc as usize]
                .iter()
                .copied()
                .collect();
            self.construct_value_with_new_target(heap, callee_val, &call_args, callee_val)
                .map(|v| {
                    self.regs[base + dst as usize] = v;
                })
        } else {
            let inst = if has_prototype_value {
                let proto = heap.closure_instance_prototype(fid);
                heap.alloc_object_with_proto_value(proto)
            } else {
                let proto_obj = match proto_obj_opt {
                    Some(p) => p,
                    None => heap.closure_prototype(fid),
                };
                heap.alloc_object_with_proto(Some(proto_obj))
            };
            let init_res = if let Some(fi) = field_init {
                let root_mark = heap.temp_roots_mark();
                heap.push_temp_root(JsValue::from_obj_id(inst));
                let r = self
                    .invoke(heap, fi, JsValue::from_obj_id(inst), &[])
                    .map(|_| ());
                heap.truncate_temp_roots(root_mark);
                r
            } else {
                Ok(())
            };
            match init_res {
                Ok(()) => self.push_or_call_closure_from_regs(
                    heap,
                    fid,
                    target_proto,
                    bound_this.unwrap_or(JsValue::from_obj_id(inst)),
                    module_exports,
                    base + args_start as usize,
                    argc as usize,
                    base + dst as usize,
                    Some(inst),
                ),
                Err(e) => Err(e),
            }
        }
    }
    fn run_loop_outcome(&mut self, heap: &mut Heap, min_depth: usize) -> JsResult<FrameOutcome> {
        // Each nested loop uses host stack, and the frame limit does not bound that use.
        let stack_pos = host_stack_position();
        if self.native_depth == 0 {
            self.native_stack_base = stack_pos;
        } else if stack_pos.abs_diff(self.native_stack_base) > self.native_stack_limit {
            cold_path();
            return Err(JsError::range_error("Maximum call stack size exceeded"));
        }
        self.native_depth += 1;
        let result = if heap.has_execution_limits() {
            cold_path();
            self.run_inner_limited(heap, min_depth)
        } else {
            self.run_inner_unlimited(heap, min_depth)
        };
        self.native_depth -= 1;
        result
    }

    #[inline(never)]
    fn run_inner_unlimited(&mut self, heap: &mut Heap, min_depth: usize) -> JsResult<FrameOutcome> {
        self.run_inner::<false>(heap, min_depth)
    }

    #[cold]
    #[inline(never)]
    fn run_inner_limited(&mut self, heap: &mut Heap, min_depth: usize) -> JsResult<FrameOutcome> {
        self.run_inner::<true>(heap, min_depth)
    }

    #[inline(always)]
    fn run_inner<const HAS_LIMITS: bool>(
        &mut self,
        heap: &mut Heap,
        min_depth: usize,
    ) -> JsResult<FrameOutcome> {
        'frame: loop {
            self.sync_gc_epoch(heap);
            let mut frame_idx = self.frames.len() - 1;
            let (mut proto_id, mut base, mut pc) = {
                let f = &self.frames[frame_idx];
                (f.proto_id as usize, f.base as usize, f.pc as usize)
            };

            let mut regs_top = self.regs_top;
            let exit = {
                let prepared = &self.prepared;
                let frames = &mut self.frames;
                let rare_frames = &mut self.rare_frames;
                let regs_vec = &mut self.regs;
                let code_slice = prepared.packed_code[proto_id].as_slice();
                assert!(pc < code_slice.len());
                let mut code_ptr = code_slice.as_ptr();
                let mut vm_ics_ptr = prepared.vm_ics[proto_id].as_ptr();
                let mut regs: &mut [JsValue; REG_WINDOW] = reg_window(regs_vec, base);

                loop {
                    if HAS_LIMITS && heap.before_instruction().is_err() {
                        cold_path();
                        break InnerExit::Terminated;
                    }
                    debug_assert!(pc < prepared.packed_code[proto_id].len());
                    // SAFETY: `pc < packed_code[proto_id].len()` holds on entry
                    // (asserted above), across packed jumps (`target < code.len()`),
                    // sequential advance (stopped by trailing `OP_ORIG` sentinel at
                    // `code.len()`), calls (`pc = 0 < len >= 1`), and returns
                    // (saved `pc <= code.len()`).
                    let instr = unsafe { *code_ptr.add(pc) };
                    pc += 1;

                    match instr.op() {
                        OP_NOP => {}
                        OP_LOAD_CONST => {
                            debug_assert!((instr.d() as usize) < prepared.consts.len());
                            // SAFETY: `lower_single` verified `idx < consts_len` and `consts` only grows.
                            regs[instr.a() as usize] =
                                unsafe { *prepared.consts.get_unchecked(instr.d() as usize) };
                        }
                        OP_LOAD_INT => {
                            regs[instr.a() as usize] = JsValue::from_i32(instr.d_i32());
                        }
                        OP_LOAD_UNDEF => {
                            regs[instr.a() as usize] = JsValue::UNDEFINED;
                        }
                        OP_LOAD_NULL => {
                            regs[instr.a() as usize] = JsValue::NULL;
                        }
                        OP_LOAD_TRUE => {
                            regs[instr.a() as usize] = JsValue::TRUE;
                        }
                        OP_LOAD_FALSE => {
                            regs[instr.a() as usize] = JsValue::FALSE;
                        }
                        OP_LOAD_THIS => {
                            debug_assert_eq!(frame_idx + 1, frames.len());
                            // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                            regs[instr.a() as usize] =
                                unsafe { frames.get_unchecked(frame_idx).this_val };
                        }
                        OP_LOAD_EMPTY => {
                            regs[instr.a() as usize] = JsValue::EMPTY;
                        }
                        OP_CHECK_TDZ => {
                            if regs[instr.a() as usize].is_empty() {
                                break InnerExit::Orig((pc - 1) as u32);
                            }
                        }
                        OP_COERCE_THIS => {
                            debug_assert_eq!(frame_idx + 1, frames.len());
                            // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                            let this_val = unsafe { frames.get_unchecked(frame_idx).this_val };
                            if !this_val.is_object_like() {
                                break InnerExit::Orig((pc - 1) as u32);
                            }
                        }
                        OP_TO_ELEM_KEY => {
                            if regs[instr.b() as usize].is_object_like()
                                && !regs[instr.a() as usize].is_nullish()
                            {
                                break InnerExit::Orig((pc - 1) as u32);
                            }
                        }
                        OP_FOR_IN_HAS => {
                            let state = regs[instr.a() as usize];
                            let idx = regs[instr.d() as usize];
                            let target = regs[instr.b() as usize];
                            if !heap.for_in_key_is_current(state, target, idx) {
                                let key = regs[instr.c() as usize];
                                match heap.for_in_has(state, target, key, idx) {
                                    Some(next) => regs[instr.a() as usize] = next,
                                    // A `Proxy` check can run JavaScript code.
                                    None => break InnerExit::Orig((pc - 1) as u32),
                                }
                            }
                        }
                        OP_MOVE => {
                            regs[instr.a() as usize] = regs[instr.b() as usize];
                        }
                        OP_GET_GLOBAL => {
                            debug_assert!((instr.d() as usize) < prepared.global_cache.len());
                            // SAFETY: `lower_single` verified `name < str_len`, and
                            // `global_cache.len() == str_ids.len()` only grows.
                            let entry =
                                unsafe { *prepared.global_cache.get_unchecked(instr.d() as usize) };
                            if entry.version == heap.globals_version {
                                regs[instr.a() as usize] = entry.value;
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SET_GLOBAL => {
                            debug_assert!((instr.d() as usize) < prepared.str_ids.len());
                            // SAFETY: `lower_single` verified `name < str_len` and `str_ids` only grows.
                            let key =
                                unsafe { *prepared.str_ids.get_unchecked(instr.d() as usize) };
                            let val = regs[instr.a() as usize];
                            if !heap.try_set_global_binding_fast(key, val) {
                                break InnerExit::Orig((pc - 1) as u32);
                            }
                        }
                        OP_GET_LOCAL_CELL => {
                            debug_assert_eq!(frame_idx + 1, frames.len());
                            // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                            let ridx = unsafe { frames.get_unchecked(frame_idx).rare_idx };
                            debug_assert_ne!(ridx, NONE_U16);
                            let uid = rare_frames[ridx as usize].local_cells[instr.d() as usize];
                            regs[instr.a() as usize] = heap.get_upvalue(uid);
                        }
                        OP_SET_LOCAL_CELL => {
                            debug_assert_eq!(frame_idx + 1, frames.len());
                            // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                            let ridx = unsafe { frames.get_unchecked(frame_idx).rare_idx };
                            debug_assert_ne!(ridx, NONE_U16);
                            let uid = rare_frames[ridx as usize].local_cells[instr.d() as usize];
                            let val = regs[instr.a() as usize];
                            heap.set_upvalue(uid, val);
                        }
                        OP_GET_UPVAL => {
                            debug_assert_eq!(frame_idx + 1, frames.len());
                            // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                            let cid = unsafe { frames.get_unchecked(frame_idx).closure_id };
                            debug_assert_ne!(cid, NONE_U32);
                            let uid = heap.get_closure(FuncId(cid)).upvalues[instr.d() as usize];
                            regs[instr.a() as usize] = heap.get_upvalue(uid);
                        }
                        OP_SET_UPVAL => {
                            debug_assert_eq!(frame_idx + 1, frames.len());
                            // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                            let cid = unsafe { frames.get_unchecked(frame_idx).closure_id };
                            debug_assert_ne!(cid, NONE_U32);
                            let uid = heap.get_closure(FuncId(cid)).upvalues[instr.d() as usize];
                            let val = regs[instr.a() as usize];
                            heap.set_upvalue(uid, val);
                        }
                        OP_ADD => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            // Keep integer accumulators on the first branch. For two doubles,
                            // skip the per-operand integer conversions in the mixed-number path.
                            if a.is_i32() && b.is_i32() {
                                regs[instr.a() as usize] = a.add_numbers(b);
                            } else if let (Some(x), Some(y)) = (a.as_f64_only(), b.as_f64_only()) {
                                regs[instr.a() as usize] = JsValue::from_f64(x + y);
                            } else if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.add_numbers(b);
                            } else if let Some(res) = vm_add_str_fast(heap, a, b) {
                                regs[instr.a() as usize] = res;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_ADD_INT_IMM => {
                            let a = regs[instr.b() as usize];
                            let imm = instr.d_i32();
                            if a.is_i32() {
                                regs[instr.a() as usize] =
                                    match a.as_i32_unchecked().checked_add(imm) {
                                        Some(s) => JsValue::from_i32(s),
                                        None => JsValue::from_f64(
                                            (a.as_i32_unchecked() as f64) + (imm as f64),
                                        ),
                                    };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SUB => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(x), Some(y)) = (a.as_f64_only(), b.as_f64_only()) {
                                regs[instr.a() as usize] = JsValue::from_f64(x - y);
                            } else if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.sub_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SUB_INT_IMM => {
                            let a = regs[instr.b() as usize];
                            let imm = instr.d_i32();
                            if a.is_i32() {
                                regs[instr.a() as usize] =
                                    match a.as_i32_unchecked().checked_sub(imm) {
                                        Some(d) => JsValue::from_i32(d),
                                        None => JsValue::from_f64(
                                            (a.as_i32_unchecked() as f64) - (imm as f64),
                                        ),
                                    };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_MUL => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(x), Some(y)) = (a.as_f64_only(), b.as_f64_only()) {
                                regs[instr.a() as usize] = JsValue::from_f64(x * y);
                            } else if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.mul_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_DIV => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.div_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_REM => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.rem_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_NEG => {
                            let v = regs[instr.b() as usize];
                            if let Some(i) = v.as_i32() {
                                regs[instr.a() as usize] = if i == 0 {
                                    JsValue::from_f64(-0.0)
                                } else if let Some(neg) = i.checked_neg() {
                                    JsValue::from_i32(neg)
                                } else {
                                    JsValue::from_f64(-(i as f64))
                                };
                            } else if let Some(n) = v.as_number() {
                                regs[instr.a() as usize] = JsValue::from_f64(-n);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_NOT => {
                            let v = regs[instr.b() as usize];
                            if let Some(i) = v.as_i32() {
                                regs[instr.a() as usize] = JsValue::from_i32(!i);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_AND => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] = JsValue::from_i32(ia & ib);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_OR => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] = JsValue::from_i32(ia | ib);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_XOR => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] = JsValue::from_i32(ia ^ ib);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SHL => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] =
                                    JsValue::from_i32(ia.wrapping_shl((ib as u32) & 0x1f));
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SHR => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] =
                                    JsValue::from_i32(ia.wrapping_shr((ib as u32) & 0x1f));
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_USHR => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                let r = (ia as u32).wrapping_shr((ib as u32) & 0x1f);
                                regs[instr.a() as usize] = if r <= i32::MAX as u32 {
                                    JsValue::from_i32(r as i32)
                                } else {
                                    JsValue::from_f64(r as f64)
                                };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_INC => {
                            let r = instr.a() as usize;
                            let v = regs[r];
                            if v.is_i32() {
                                regs[r] = match v.as_i32_unchecked().checked_add(1) {
                                    Some(n) => JsValue::from_i32(n),
                                    None => JsValue::from_f64((v.as_i32_unchecked() as f64) + 1.0),
                                };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_DEC => {
                            let r = instr.a() as usize;
                            let v = regs[r];
                            if v.is_i32() {
                                regs[r] = match v.as_i32_unchecked().checked_sub(1) {
                                    Some(n) => JsValue::from_i32(n),
                                    None => JsValue::from_f64((v.as_i32_unchecked() as f64) - 1.0),
                                };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_NOT => {
                            let b = !heap.to_boolean(regs[instr.b() as usize]);
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_STRICT_EQ => {
                            let b =
                                heap.strict_eq(regs[instr.b() as usize], regs[instr.c() as usize]);
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_STRICT_NE => {
                            let b =
                                !heap.strict_eq(regs[instr.b() as usize], regs[instr.c() as usize]);
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_EQ => {
                            let lhs = regs[instr.b() as usize];
                            let rhs = regs[instr.c() as usize];
                            if loose_eq_needs_invoker(lhs, rhs) {
                                break InnerExit::Orig((pc - 1) as u32);
                            }
                            regs[instr.a() as usize] =
                                JsValue::from_bool(heap.abstract_eq(lhs, rhs));
                        }
                        OP_NE => {
                            let lhs = regs[instr.b() as usize];
                            let rhs = regs[instr.c() as usize];
                            if loose_eq_needs_invoker(lhs, rhs) {
                                break InnerExit::Orig((pc - 1) as u32);
                            }
                            regs[instr.a() as usize] =
                                JsValue::from_bool(!heap.abstract_eq(lhs, rhs));
                        }
                        OP_LT => {
                            let Some(b) =
                                fast_less_than(regs[instr.b() as usize], regs[instr.c() as usize])
                            else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_LE => {
                            let Some(b) =
                                fast_less_eq(regs[instr.b() as usize], regs[instr.c() as usize])
                            else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_GT => {
                            let Some(b) =
                                fast_less_than(regs[instr.c() as usize], regs[instr.b() as usize])
                            else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_GE => {
                            let Some(b) =
                                fast_less_eq(regs[instr.c() as usize], regs[instr.b() as usize])
                            else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_JUMP_FWD => {
                            pc = instr.d() as usize;
                        }
                        OP_JUMP_BACK => {
                            pc = instr.d() as usize;
                            if heap.alloc_since_gc >= heap.gc_threshold {
                                cold_path();
                                break InnerExit::GcSafepoint;
                            }
                        }
                        OP_JUMP_IF_FALSE_FWD => {
                            if !heap.to_boolean(regs[instr.a() as usize]) {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_JUMP_IF_FALSE_BACK => {
                            if !heap.to_boolean(regs[instr.a() as usize]) {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_JUMP_IF_TRUE_FWD => {
                            if heap.to_boolean(regs[instr.a() as usize]) {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_JUMP_IF_TRUE_BACK => {
                            if heap.to_boolean(regs[instr.a() as usize]) {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_JUMP_IF_NULLISH_FWD => {
                            if regs[instr.a() as usize].is_nullish() {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_JUMP_IF_NULLISH_BACK => {
                            if regs[instr.a() as usize].is_nullish() {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_JUMP_IF_NOT_NULLISH_FWD => {
                            if !regs[instr.a() as usize].is_nullish() {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_JUMP_IF_NOT_NULLISH_BACK => {
                            if !regs[instr.a() as usize].is_nullish() {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_LT_JUMP_FALSE_FWD => {
                            let Some(b) =
                                fast_less_than(regs[instr.a() as usize], regs[instr.b() as usize])
                            else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            if !b {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_LT_JUMP_FALSE_BACK => {
                            let Some(b) =
                                fast_less_than(regs[instr.a() as usize], regs[instr.b() as usize])
                            else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            if !b {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_LE_JUMP_FALSE_FWD => {
                            let Some(b) =
                                fast_less_eq(regs[instr.a() as usize], regs[instr.b() as usize])
                            else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            if !b {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_LE_JUMP_FALSE_BACK => {
                            let Some(b) =
                                fast_less_eq(regs[instr.a() as usize], regs[instr.b() as usize])
                            else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            if !b {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_LT_INT_IMM_JUMP_FALSE_FWD => {
                            let a = regs[instr.a() as usize];
                            let imm = instr.bc_i16() as i32;
                            let cond = if a.is_i32() {
                                a.as_i32_unchecked() < imm
                            } else if a.is_number() {
                                a.as_number().unwrap() < imm as f64
                            } else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            if !cond {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_LT_INT_IMM_JUMP_FALSE_BACK => {
                            let a = regs[instr.a() as usize];
                            let imm = instr.bc_i16() as i32;
                            let cond = if a.is_i32() {
                                a.as_i32_unchecked() < imm
                            } else if a.is_number() {
                                a.as_number().unwrap() < imm as f64
                            } else {
                                break InnerExit::Orig((pc - 1) as u32);
                            };
                            if !cond {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_GT_JUMP_FALSE_FWD => {
                            let Some(b) =
                                fast_less_than(regs[instr.b() as usize], regs[instr.a() as usize])
                            else {
                                break InnerExit::Slow((pc - 1) as u32);
                            };
                            if !b {
                                pc = instr.d() as usize;
                            } else {
                                pc += 1;
                            }
                        }
                        OP_GT_JUMP_FALSE_BACK => {
                            let Some(b) =
                                fast_less_than(regs[instr.b() as usize], regs[instr.a() as usize])
                            else {
                                break InnerExit::Slow((pc - 1) as u32);
                            };
                            if !b {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            } else {
                                pc += 1;
                            }
                        }
                        OP_GT_INT_IMM_JUMP_FALSE_FWD => {
                            let a = regs[instr.a() as usize];
                            let imm = instr.bc_i16() as i32;
                            let cond = if a.is_i32() {
                                a.as_i32_unchecked() > imm
                            } else if a.is_number() {
                                a.as_number().unwrap() > imm as f64
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            };
                            if !cond {
                                pc = instr.d() as usize;
                            } else {
                                pc += 2;
                            }
                        }
                        OP_GT_INT_IMM_JUMP_FALSE_BACK => {
                            let a = regs[instr.a() as usize];
                            let imm = instr.bc_i16() as i32;
                            let cond = if a.is_i32() {
                                a.as_i32_unchecked() > imm
                            } else if a.is_number() {
                                a.as_number().unwrap() > imm as f64
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            };
                            if !cond {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            } else {
                                pc += 2;
                            }
                        }
                        OP_GE_JUMP_FALSE_FWD => {
                            let Some(b) =
                                fast_less_eq(regs[instr.b() as usize], regs[instr.a() as usize])
                            else {
                                break InnerExit::Slow((pc - 1) as u32);
                            };
                            if !b {
                                pc = instr.d() as usize;
                            } else {
                                pc += 1;
                            }
                        }
                        OP_GE_JUMP_FALSE_BACK => {
                            let Some(b) =
                                fast_less_eq(regs[instr.b() as usize], regs[instr.a() as usize])
                            else {
                                break InnerExit::Slow((pc - 1) as u32);
                            };
                            if !b {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            } else {
                                pc += 1;
                            }
                        }
                        OP_NEW_OBJECT => {
                            let oid = heap.alloc_object_with_capacity(instr.d() as usize);
                            regs[instr.a() as usize] = JsValue::from_obj_id(oid);
                            if heap.alloc_since_gc >= heap.gc_threshold {
                                cold_path();
                                break InnerExit::GcSafepoint;
                            }
                        }
                        OP_NEW_ARRAY => {
                            let count = instr.d() as usize;
                            let elems = if count == 0 {
                                Vec::new()
                            } else {
                                let s = instr.b() as usize;
                                regs[s..s + count].to_vec()
                            };
                            let aid = heap.alloc_array(elems);
                            regs[instr.a() as usize] = JsValue::from_arr_id(aid);
                            if heap.alloc_since_gc >= heap.gc_threshold {
                                cold_path();
                                break InnerExit::GcSafepoint;
                            }
                        }
                        OP_ARRAY_PUSH => {
                            if let Some(aid) = regs[instr.a() as usize].as_arr_id() {
                                let v = regs[instr.b() as usize];
                                if HAS_LIMITS && heap.charge_array_growth(1).is_err() {
                                    cold_path();
                                    break InnerExit::Terminated;
                                }
                                heap.get_array_mut(aid).elements.push(v);
                                heap.sync_array_view(aid);
                            }
                        }
                        OP_GET_PROP => {
                            let target = regs[instr.b() as usize];
                            if let Some(oid) = target.as_obj_id() {
                                debug_assert!(
                                    (instr.d() as usize) < prepared.vm_ics[proto_id].len()
                                );
                                // SAFETY: `lower_single` verified `ic < ic_count == vm_ics[proto_id].len()`.
                                if let Some(val) = unsafe {
                                    (&*vm_ics_ptr.add(instr.d() as usize)).get_prop_fast(heap, oid)
                                } {
                                    regs[instr.a() as usize] = val;
                                } else {
                                    break InnerExit::Slow((pc - 1) as u32);
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_GET_LENGTH => {
                            let target = regs[instr.b() as usize];
                            if let Some(aid) = target.as_arr_id() {
                                regs[instr.a() as usize] =
                                    from_usize_len(heap.get_array(aid).elements.len());
                            } else if let Some(sid) = target.as_str_id() {
                                regs[instr.a() as usize] =
                                    from_usize_len(heap.string_utf16_len(sid));
                            } else if let Some(oid) = target.as_obj_id() {
                                debug_assert!(
                                    (instr.d() as usize) < prepared.vm_ics[proto_id].len()
                                );
                                // SAFETY: `lower_single` verified `ic < ic_count == vm_ics[proto_id].len()`.
                                if let Some(val) = unsafe {
                                    (&*vm_ics_ptr.add(instr.d() as usize)).get_prop_fast(heap, oid)
                                } {
                                    regs[instr.a() as usize] = val;
                                } else {
                                    break InnerExit::Slow((pc - 1) as u32);
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SET_PROP => {
                            let target = regs[instr.a() as usize];
                            let v = regs[instr.b() as usize];
                            if let Some(oid) = target.as_obj_id() {
                                debug_assert!(
                                    (instr.d() as usize) < prepared.vm_ics[proto_id].len()
                                );
                                // SAFETY: `lower_single` verified `ic < ic_count == vm_ics[proto_id].len()`.
                                if unsafe {
                                    (&*vm_ics_ptr.add(instr.d() as usize))
                                        .set_prop_fast(heap, oid, v)
                                } {
                                    continue;
                                }
                            }
                            break InnerExit::Slow((pc - 1) as u32);
                        }
                        OP_GET_ELEM => {
                            let target = regs[instr.b() as usize];
                            let k = regs[instr.c() as usize];
                            if let Some(aid) = target.as_arr_id()
                                && let Some(idx) = k.as_i32()
                                && idx >= 0
                                && let arr = heap.get_array(aid)
                                && arr.extra_props.is_none()
                                && let Some(&v) = arr.elements.get(idx as usize)
                                && !v.is_empty()
                            {
                                regs[instr.a() as usize] = v;
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SET_ELEM => {
                            let target = regs[instr.a() as usize];
                            let k = regs[instr.b() as usize];
                            let v = regs[instr.c() as usize];
                            if let Some(aid) = target.as_arr_id()
                                && let Some(idx) = k.as_i32()
                                && idx >= 0
                                && let arr = heap.get_array_mut(aid)
                                && arr.extra_props.is_none()
                            {
                                let i = idx as usize;
                                if arr.frozen {
                                    break InnerExit::Slow((pc - 1) as u32);
                                }
                                // An array without `extra_props` is extensible.
                                if i < arr.elements.len() {
                                    arr.elements[i] = v;
                                } else if arr.length_writable {
                                    if i >= sje_runtime::heap::MAX_DENSE_ARRAY_LENGTH {
                                        cold_path();
                                        break InnerExit::Slow((pc - 1) as u32);
                                    }
                                    if HAS_LIMITS {
                                        if heap.resize_array_elements(aid, i + 1).is_err() {
                                            cold_path();
                                            break InnerExit::Terminated;
                                        }
                                        heap.get_array_mut(aid).elements[i] = v;
                                    } else {
                                        let grown = i + 1 - arr.elements.len();
                                        if grown == 1 {
                                            arr.elements.push(v);
                                        } else {
                                            arr.elements.resize(i + 1, JsValue::EMPTY);
                                            arr.elements[i] = v;
                                        }
                                        heap.sync_array_view(aid);
                                        heap.charge_gc_growth(grown * size_of::<JsValue>());
                                    }
                                } else {
                                    break InnerExit::Slow((pc - 1) as u32);
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_DEFINE_OWN_PROP => {
                            let target = regs[instr.a() as usize];
                            let v = regs[instr.b() as usize];
                            debug_assert!((instr.d() as usize) < prepared.str_ids.len());
                            // SAFETY: `lower_single` verified `key < str_len` and `str_ids` only grows.
                            let key =
                                unsafe { *prepared.str_ids.get_unchecked(instr.d() as usize) };
                            if !vm_define_own_prop_fast(heap, target, key, v) {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_CALL_SELF => {
                            let arg0 = regs[instr.b() as usize];
                            let next_frame = frame_idx + 1;
                            let d = instr.d();
                            let num_regs = (d & 0xffff) as usize;
                            let new_base = base + num_regs;
                            let new_top = new_base + num_regs;
                            if !HAS_LIMITS
                                && next_frame < frames.capacity().min(MAX_CALL_DEPTH)
                                && new_top + REG_WINDOW <= regs_vec.len()
                                && prepared.known_function_bound(heap, proto_id as u32)
                            {
                                debug_assert_eq!(regs_top, new_base);
                                debug_assert_eq!(next_frame, frames.len());
                                let copy_n = instr.c() as usize;
                                let zero_regs = (d >> 16) as usize;
                                // SAFETY: `next_frame < frames.capacity()`,
                                // `new_top + REG_WINDOW <= regs_vec.len()`, and `lower_single`
                                // verified `b + copy_n <= num_regs.min(256)` and
                                // `copy_n + zero_regs <= num_regs`.
                                unsafe {
                                    let ptr = regs_vec.as_mut_ptr();
                                    let dst_ptr = ptr.add(new_base);
                                    if ((d >> 16) | (instr.c() as u32 ^ 1)) == 0 {
                                        *dst_ptr = arg0;
                                    } else {
                                        cold_path();
                                        prepare_call_self_regs_general(
                                            ptr,
                                            base + instr.b() as usize,
                                            new_base,
                                            copy_n,
                                            zero_regs,
                                        );
                                    }
                                    regs_top = new_top;
                                    let frames_ptr = frames.as_mut_ptr();
                                    (*frames_ptr.add(frame_idx)).pc = pc as u32;
                                    frames_ptr.add(next_frame).write(CallFrame {
                                        base: new_base as u32,
                                        pc: 0,
                                        proto_id: proto_id as u32,
                                        closure_id: NONE_U32,
                                        construct_obj: NONE_U32,
                                        rare_idx: NONE_U16,
                                        ret_dst: instr.a() as u16,
                                        this_val: JsValue::UNDEFINED,
                                    });
                                    frames.set_len(next_frame + 1);
                                    regs = &mut *(dst_ptr as *mut [JsValue; REG_WINDOW]);
                                }
                                frame_idx = next_frame;
                                base = new_base;
                                pc = 0;
                            } else {
                                cold_path();
                                break InnerExit::Orig((pc - 1) as u32);
                            }
                        }
                        OP_CALL_KNOWN => {
                            let target_proto = instr.d();
                            debug_assert!((target_proto as usize) < prepared.func_meta.len());
                            // SAFETY: `lower_single` verified `proto_id < funcs_len`,
                            // and `func_meta` only grows.
                            let meta =
                                unsafe { *prepared.func_meta.get_unchecked(target_proto as usize) };
                            let next_frame = frame_idx + 1;
                            if !HAS_LIMITS
                                && meta.is_simple
                                && next_frame < frames.capacity().min(MAX_CALL_DEPTH)
                                && prepared.known_function_bound(heap, target_proto)
                            {
                                let caller_args_start = base + instr.b() as usize;
                                let copy_n = (instr.c() as usize).min(meta.arity as usize);
                                let (new_base, new_regs) = push_simple_regs(
                                    regs_vec,
                                    &mut regs_top,
                                    caller_args_start,
                                    copy_n,
                                    meta.num_regs as usize,
                                    meta.init_regs as usize,
                                );
                                debug_assert_eq!(next_frame, frames.len());
                                // SAFETY: `frame_idx < next_frame < frames.capacity()`.
                                unsafe {
                                    let frames_ptr = frames.as_mut_ptr();
                                    (*frames_ptr.add(frame_idx)).pc = pc as u32;
                                    frames_ptr.add(next_frame).write(CallFrame {
                                        base: new_base as u32,
                                        pc: 0,
                                        proto_id: target_proto,
                                        closure_id: NONE_U32,
                                        construct_obj: NONE_U32,
                                        rare_idx: NONE_U16,
                                        ret_dst: instr.a() as u16,
                                        this_val: JsValue::UNDEFINED,
                                    });
                                    frames.set_len(next_frame + 1);
                                }
                                let target_idx = target_proto as usize;
                                if target_idx != proto_id {
                                    proto_id = target_idx;
                                    // SAFETY: `packed_code` and `vm_ics` match `func_meta.len()`.
                                    unsafe {
                                        code_ptr =
                                            prepared.packed_code.get_unchecked(proto_id).as_ptr();
                                        vm_ics_ptr =
                                            prepared.vm_ics.get_unchecked(proto_id).as_ptr();
                                    }
                                }
                                frame_idx = next_frame;
                                base = new_base;
                                pc = 0;
                                regs = new_regs;
                            } else {
                                cold_path();
                                break InnerExit::CallKnown {
                                    dst: instr.a(),
                                    args_start: instr.b(),
                                    argc: instr.c(),
                                    proto_id: target_proto,
                                };
                            }
                        }
                        OP_CALL => {
                            let callee_val = regs[instr.b() as usize];
                            if let Some(fid) = callee_val.as_func_id() {
                                let cl = heap.get_closure(fid);
                                let target_proto = cl.proto_id;
                                let meta = prepared.func_meta[target_proto as usize];
                                let next_frame = frame_idx + 1;
                                if !HAS_LIMITS
                                    && meta.is_simple
                                    && cl.module_exports.is_none()
                                    && !cl.is_class_constructor
                                    && next_frame < frames.capacity().min(MAX_CALL_DEPTH)
                                {
                                    let effective_this =
                                        cl.bound_this.unwrap_or(JsValue::UNDEFINED);
                                    let caller_args_start = base + instr.c() as usize;
                                    let copy_n = (instr.d() as usize).min(meta.arity as usize);
                                    let (new_base, new_regs) = push_simple_regs(
                                        regs_vec,
                                        &mut regs_top,
                                        caller_args_start,
                                        copy_n,
                                        meta.num_regs as usize,
                                        meta.init_regs as usize,
                                    );
                                    debug_assert_eq!(next_frame, frames.len());
                                    // SAFETY: `frame_idx < next_frame < frames.capacity()`.
                                    unsafe {
                                        let frames_ptr = frames.as_mut_ptr();
                                        (*frames_ptr.add(frame_idx)).pc = pc as u32;
                                        frames_ptr.add(next_frame).write(CallFrame {
                                            base: new_base as u32,
                                            pc: 0,
                                            proto_id: target_proto,
                                            closure_id: fid.0,
                                            construct_obj: NONE_U32,
                                            rare_idx: NONE_U16,
                                            ret_dst: instr.a() as u16,
                                            this_val: effective_this,
                                        });
                                        frames.set_len(next_frame + 1);
                                    }
                                    let target_idx = target_proto as usize;
                                    if target_idx != proto_id {
                                        proto_id = target_idx;
                                        // SAFETY: `target_proto` passed bounds check against
                                        // `func_meta`, which matches `packed_code` and `vm_ics`.
                                        unsafe {
                                            code_ptr = prepared
                                                .packed_code
                                                .get_unchecked(proto_id)
                                                .as_ptr();
                                            vm_ics_ptr =
                                                prepared.vm_ics.get_unchecked(proto_id).as_ptr();
                                        }
                                    }
                                    frame_idx = next_frame;
                                    base = new_base;
                                    pc = 0;
                                    regs = new_regs;
                                    continue;
                                }
                            }
                            break InnerExit::Call {
                                dst: instr.a(),
                                callee: instr.b(),
                                args_start: instr.c(),
                                argc: instr.d(),
                            };
                        }
                        OP_CALL_PUSH_1 => {
                            if let Some(aid) = regs[instr.b() as usize].as_arr_id()
                                && let Some(len) =
                                    heap.array_push_one_fast(aid, regs[instr.c() as usize])
                            {
                                regs[instr.a() as usize] = from_usize_len(len);
                            } else {
                                break InnerExit::CallMethod((pc - 1) as u32);
                            }
                        }
                        OP_CALL_METHOD => {
                            break InnerExit::CallMethod((pc - 1) as u32);
                        }
                        OP_CONSTRUCT => {
                            break InnerExit::Construct {
                                dst: instr.a(),
                                callee: instr.b(),
                                args_start: instr.c(),
                                argc: instr.d(),
                            };
                        }
                        OP_RETURN => {
                            let mut ret_val = regs[instr.a() as usize];
                            debug_assert_eq!(frame_idx + 1, frames.len());
                            regs_top = base;
                            let frames_ptr = frames.as_ptr();
                            // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                            let (finished_ret_dst, finished_rare_idx, finished_construct_obj) = unsafe {
                                let f = &*frames_ptr.add(frame_idx);
                                debug_assert_eq!(f.base as usize, base);
                                (f.ret_dst, f.rare_idx, f.construct_obj)
                            };
                            if ((!finished_construct_obj) | ((!finished_rare_idx) as u32)) == 0
                                && frame_idx > min_depth
                            {
                                // SAFETY: `CallFrame: Copy` and `0 < frame_idx < frames.len()`.
                                let caller_proto = unsafe {
                                    let caller = &*frames_ptr.add(frame_idx - 1);
                                    let caller_proto = caller.proto_id as usize;
                                    base = caller.base as usize;
                                    pc = caller.pc as usize;
                                    frames.set_len(frame_idx);
                                    caller_proto
                                };
                                frame_idx -= 1;
                                if caller_proto != proto_id {
                                    proto_id = caller_proto;
                                    // SAFETY: Every active frame has a valid `proto_id`.
                                    unsafe {
                                        code_ptr =
                                            prepared.packed_code.get_unchecked(proto_id).as_ptr();
                                        vm_ics_ptr =
                                            prepared.vm_ics.get_unchecked(proto_id).as_ptr();
                                    }
                                }
                                debug_assert_ne!(finished_ret_dst, NONE_U16);
                                debug_assert!(base + (finished_ret_dst as usize) < regs_vec.len());
                                // SAFETY: Every frame with `frame_idx > min_depth` has a caller-relative
                                // `ret_dst` validated `< caller_num_regs`, and `base + REG_WINDOW <= regs_vec.len()`.
                                unsafe {
                                    let caller_ptr = regs_vec.as_mut_ptr().add(base);
                                    *caller_ptr.add(finished_ret_dst as usize) = ret_val;
                                    regs = &mut *(caller_ptr as *mut [JsValue; REG_WINDOW]);
                                }
                                debug_assert!(pc < prepared.packed_code[proto_id].len());
                            } else {
                                cold_path();
                                if finished_rare_idx != NONE_U16 {
                                    // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                                    let finished_closure_id =
                                        unsafe { frames.get_unchecked(frame_idx).closure_id };
                                    // SAFETY: `CallFrame: Copy` (no Drop) and `frame_idx < frames.len()`.
                                    unsafe { frames.set_len(frame_idx) };
                                    match resolve_rare_return(
                                        heap,
                                        rare_frames,
                                        finished_rare_idx,
                                        finished_construct_obj,
                                        finished_closure_id,
                                        ret_val,
                                    ) {
                                        Ok(v) => ret_val = v,
                                        Err(exit) => break exit,
                                    }
                                } else {
                                    // SAFETY: `CallFrame: Copy` (no Drop) and `frame_idx < frames.len()`.
                                    unsafe { frames.set_len(frame_idx) };
                                    if finished_construct_obj != NONE_U32
                                        && !ret_val.is_object_like()
                                    {
                                        ret_val =
                                            JsValue::from_obj_id(ObjId(finished_construct_obj));
                                    }
                                }
                                if frame_idx <= min_depth {
                                    break InnerExit::Returned(ret_val);
                                }
                                frame_idx -= 1;
                                // SAFETY: `frame_idx` was `> min_depth >= 0`, so `frame_idx < frames.len()`.
                                let caller = unsafe { frames.get_unchecked(frame_idx) };
                                let caller_proto = caller.proto_id as usize;
                                base = caller.base as usize;
                                pc = caller.pc as usize;
                                if caller_proto != proto_id {
                                    proto_id = caller_proto;
                                    // SAFETY: Every active frame has a valid `proto_id`.
                                    unsafe {
                                        code_ptr =
                                            prepared.packed_code.get_unchecked(proto_id).as_ptr();
                                        vm_ics_ptr =
                                            prepared.vm_ics.get_unchecked(proto_id).as_ptr();
                                    }
                                }
                                debug_assert_ne!(finished_ret_dst, NONE_U16);
                                debug_assert!(base + (finished_ret_dst as usize) < regs_vec.len());
                                // SAFETY: Every frame with `frame_idx > min_depth` has a caller-relative
                                // `ret_dst` validated `< caller_num_regs`, and `base + REG_WINDOW <= regs_vec.len()`.
                                unsafe {
                                    let caller_ptr = regs_vec.as_mut_ptr().add(base);
                                    *caller_ptr.add(finished_ret_dst as usize) = ret_val;
                                    regs = &mut *(caller_ptr as *mut [JsValue; REG_WINDOW]);
                                }
                                debug_assert!(pc < prepared.packed_code[proto_id].len());
                            }
                        }
                        OP_SLOW => {
                            break InnerExit::Slow(instr.d());
                        }
                        OP_MUL_INT_IMM => {
                            let a = regs[instr.b() as usize];
                            if a.is_number() {
                                pc += 1;
                                regs[instr.a() as usize] =
                                    a.mul_numbers(JsValue::from_i32(instr.d_i32()));
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_REM_INT_IMM => {
                            let a = regs[instr.b() as usize];
                            let imm = instr.d_i32();
                            if a.is_i32() && imm > 0 {
                                let ia = a.as_i32_unchecked();
                                let r = ia % imm;
                                pc += 1;
                                regs[instr.a() as usize] = if r == 0 && ia < 0 {
                                    JsValue::from_f64(-0.0)
                                } else {
                                    JsValue::from_i32(r)
                                };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SHR_INT_IMM => {
                            let a = regs[instr.b() as usize];
                            if let Some(ia) = a.as_i32() {
                                pc += 1;
                                regs[instr.a() as usize] =
                                    JsValue::from_i32(ia.wrapping_shr(instr.d()));
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_OR_INT_IMM => {
                            let a = regs[instr.b() as usize];
                            if let Some(ia) = a.as_i32() {
                                pc += instr.c() as usize;
                                regs[instr.a() as usize] = JsValue::from_i32(ia | instr.d_i32());
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_INC_LT_BACK => {
                            let r = instr.a() as usize;
                            let v = regs[r];
                            let lim = regs[instr.b() as usize];
                            if v.is_i32()
                                && lim.is_i32()
                                && let Some(next) = v.as_i32_unchecked().checked_add(1)
                            {
                                regs[r] = JsValue::from_i32(next);
                                if next < lim.as_i32_unchecked() {
                                    pc = instr.d() as usize;
                                    if heap.alloc_since_gc >= heap.gc_threshold {
                                        cold_path();
                                        break InnerExit::GcSafepoint;
                                    }
                                } else {
                                    pc += instr.c() as usize;
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_INC_LE_BACK => {
                            let r = instr.a() as usize;
                            let v = regs[r];
                            let lim = regs[instr.b() as usize];
                            if v.is_i32()
                                && lim.is_i32()
                                && let Some(next) = v.as_i32_unchecked().checked_add(1)
                            {
                                regs[r] = JsValue::from_i32(next);
                                if next <= lim.as_i32_unchecked() {
                                    pc = instr.d() as usize;
                                    if heap.alloc_since_gc >= heap.gc_threshold {
                                        cold_path();
                                        break InnerExit::GcSafepoint;
                                    }
                                } else {
                                    pc += instr.c() as usize;
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_INC_LT_INT_IMM_BACK => {
                            let r = instr.a() as usize;
                            let v = regs[r];
                            if v.is_i32()
                                && let Some(next) = v.as_i32_unchecked().checked_add(1)
                            {
                                regs[r] = JsValue::from_i32(next);
                                if next < instr.bc_i16() as i32 {
                                    pc = instr.d() as usize;
                                    if heap.alloc_since_gc >= heap.gc_threshold {
                                        cold_path();
                                        break InnerExit::GcSafepoint;
                                    }
                                } else {
                                    pc += 1;
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_ADD_LE_BACK => {
                            let r = instr.a() as usize;
                            let v = regs[r];
                            let step = regs[instr.b() as usize];
                            let lim = regs[instr.c() as usize];
                            if v.is_i32()
                                && step.is_i32()
                                && lim.is_i32()
                                && let Some(next) =
                                    v.as_i32_unchecked().checked_add(step.as_i32_unchecked())
                            {
                                regs[r] = JsValue::from_i32(next);
                                if next <= lim.as_i32_unchecked() {
                                    pc = instr.d() as usize;
                                    if heap.alloc_since_gc >= heap.gc_threshold {
                                        cold_path();
                                        break InnerExit::GcSafepoint;
                                    }
                                } else {
                                    pc += 1;
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_ADD_UPVAL_INT_IMM => {
                            debug_assert_eq!(frame_idx + 1, frames.len());
                            // SAFETY: `frame_idx == frames.len() - 1 < frames.len()`.
                            let cid = unsafe { frames.get_unchecked(frame_idx).closure_id };
                            debug_assert_ne!(cid, NONE_U32);
                            if let Some(v) = add_upval_int_imm_fast(
                                heap,
                                cid,
                                instr.d() as usize,
                                instr.bc_i16() as i32,
                            ) {
                                regs[instr.a() as usize] = v;
                                pc += 2;
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        _ => {
                            cold_path();
                            break InnerExit::Orig((pc - 1) as u32);
                        }
                    }
                }
            };
            self.regs_top = regs_top;

            match exit {
                InnerExit::Returned(ret_val) => return Ok(FrameOutcome::Returned(ret_val)),
                InnerExit::Terminated => {
                    cold_path();
                    debug_assert!(HAS_LIMITS);
                    heap.check_execution()?;
                    unreachable!("terminated inner exit without termination reason");
                }
                InnerExit::DerivedReturnTypeError => {
                    cold_path();
                    let err = JsError::type_error(
                        "Derived constructors may only return object or undefined",
                    );
                    if !self.handle_exception(heap, &err, min_depth) {
                        return Err(err);
                    }
                }
                InnerExit::DerivedReturnRefError => {
                    cold_path();
                    let err = JsError::reference_error(
                        "Must call super constructor in derived class before returning from derived constructor",
                    );
                    if !self.handle_exception(heap, &err, min_depth) {
                        return Err(err);
                    }
                }
                InnerExit::CallKnown {
                    dst,
                    args_start,
                    argc,
                    proto_id: target_proto,
                } => {
                    self.frames[frame_idx].pc = pc as u32;
                    if let Err(err) = self.call_known(
                        heap,
                        target_proto,
                        base + dst as usize,
                        base + args_start as usize,
                        argc as usize,
                    ) {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::Call {
                    dst,
                    callee,
                    args_start,
                    argc,
                } => {
                    self.frames[frame_idx].pc = pc as u32;
                    let callee_val = self.regs[base + callee as usize];
                    if let Err(err) = self.dispatch_call_from_regs(
                        heap,
                        callee_val,
                        JsValue::UNDEFINED,
                        base + args_start as usize,
                        argc as usize,
                        base + dst as usize,
                        None,
                    ) {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::CallMethod(orig_pc) => {
                    self.frames[frame_idx].pc = pc as u32;
                    if let Err(err) = self.exec_call_method_at(heap, proto_id, base, orig_pc) {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::Construct {
                    dst,
                    callee,
                    args_start,
                    argc,
                } => {
                    self.frames[frame_idx].pc = pc as u32;
                    if let Err(err) = self.exec_construct(
                        heap,
                        base,
                        dst as u16,
                        callee as u16,
                        args_start as u16,
                        argc as u16,
                    ) {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::GcSafepoint => {
                    self.frames[frame_idx].pc = pc as u32;
                    self.maybe_gc(heap);
                }
                InnerExit::Slow(orig_pc) => {
                    let packed = self.prepared.packed_code[proto_id][orig_pc as usize];
                    if packed.op() >= OP_MUL_INT_IMM
                        || matches!(
                            packed.op(),
                            OP_GT_JUMP_FALSE_FWD
                                | OP_GT_JUMP_FALSE_BACK
                                | OP_GE_JUMP_FALSE_FWD
                                | OP_GE_JUMP_FALSE_BACK
                                | OP_GT_INT_IMM_JUMP_FALSE_FWD
                                | OP_GT_INT_IMM_JUMP_FALSE_BACK
                        )
                    {
                        cold_path();
                        if let Some(ret) = self.exec_fused_slow(
                            heap, frame_idx, proto_id, base, min_depth, orig_pc, packed,
                        )? {
                            return Ok(ret);
                        }
                    } else {
                        self.frames[frame_idx].pc = pc as u32;
                        let instr = self.prepared.module.functions[proto_id].code[orig_pc as usize];
                        if let Err(err) =
                            self.exec_slow_instr(heap, frame_idx, proto_id, base, instr)
                        {
                            cold_path();
                            if !self.handle_exception(heap, &err, min_depth) {
                                return Err(err);
                            }
                        } else if heap.alloc_since_gc >= heap.gc_threshold {
                            cold_path();
                            self.maybe_gc(heap);
                        }
                    }
                }
                InnerExit::Orig(orig_pc) => {
                    cold_path();
                    self.frames[frame_idx].pc = pc as u32;
                    let instr = self.prepared.module.functions[proto_id].code[orig_pc as usize];
                    match self.exec_orig_instr(heap, frame_idx, proto_id, base, min_depth, instr) {
                        Ok(Some(ret)) => return Ok(ret),
                        Ok(None) => {
                            if heap.alloc_since_gc >= heap.gc_threshold {
                                cold_path();
                                self.maybe_gc(heap);
                            }
                        }
                        Err(err) => {
                            cold_path();
                            if !self.handle_exception(heap, &err, min_depth) {
                                return Err(err);
                            }
                        }
                    }
                }
            }
            continue 'frame;
        }
    }

    /// Executes the original instruction sequence of a fused packed superinstruction
    /// when its fast path cannot complete (non-integer operands, overflow, or side effects).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn exec_fused_slow(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        proto_id: usize,
        base: usize,
        min_depth: usize,
        orig_pc: u32,
        packed: PackedInstr,
    ) -> JsResult<Option<FrameOutcome>> {
        let skip = match packed.op() {
            OP_BIT_OR_INT_IMM | OP_INC_LT_BACK | OP_INC_LE_BACK => packed.c() as usize,
            OP_INC_LT_INT_IMM_BACK | OP_ADD_LE_BACK => {
                if matches!(
                    self.prepared.module.functions[proto_id]
                        .code
                        .get(orig_pc as usize + 1),
                    Some(Instr::Jump { .. })
                ) {
                    1
                } else {
                    2
                }
            }
            OP_GT_INT_IMM_JUMP_FALSE_FWD | OP_GT_INT_IMM_JUMP_FALSE_BACK => 2,
            _ => 1,
        };
        let mut cur_pc = orig_pc as usize;
        let end_pc = cur_pc + skip + 1;
        while cur_pc < end_pc {
            let next_pc = cur_pc + 1;
            self.frames[frame_idx].pc = next_pc as u32;
            let instr = self.prepared.module.functions[proto_id].code[cur_pc];
            match self.exec_orig_instr(heap, frame_idx, proto_id, base, min_depth, instr) {
                Ok(Some(ret)) => return Ok(Some(ret)),
                Ok(None) => {
                    if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                    if self.frames[frame_idx].pc as usize != next_pc {
                        break;
                    }
                    cur_pc = next_pc;
                }
                Err(err) => {
                    cold_path();
                    if !self.handle_exception(heap, &err, min_depth) {
                        return Err(err);
                    }
                    break;
                }
            }
        }
        Ok(None)
    }

    /// Executes an original [`Instr`] escaped from the 8-byte packed stream
    /// (cold instructions and wide `>= 256`-register instructions).
    #[cold]
    #[inline(never)]
    fn exec_orig_instr(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        proto_id: usize,
        base: usize,
        min_depth: usize,
        instr: Instr,
    ) -> JsResult<Option<FrameOutcome>> {
        match instr {
            Instr::Nop => Ok(None),
            Instr::LoadConst { dst, idx } => {
                self.regs[base + dst as usize] = self.prepared.consts[idx as usize];
                Ok(None)
            }
            Instr::LoadInt { dst, imm } => {
                self.regs[base + dst as usize] = JsValue::from_i32(imm);
                Ok(None)
            }
            Instr::LoadUndef { dst } => {
                self.regs[base + dst as usize] = JsValue::UNDEFINED;
                Ok(None)
            }
            Instr::LoadNull { dst } => {
                self.regs[base + dst as usize] = JsValue::NULL;
                Ok(None)
            }
            Instr::LoadTrue { dst } => {
                self.regs[base + dst as usize] = JsValue::TRUE;
                Ok(None)
            }
            Instr::LoadFalse { dst } => {
                self.regs[base + dst as usize] = JsValue::FALSE;
                Ok(None)
            }
            Instr::LoadThis { dst } => {
                self.regs[base + dst as usize] = self.frames[frame_idx].this_val;
                Ok(None)
            }
            Instr::CoerceThis => {
                let this_val = self.frames[frame_idx].this_val;
                let coerced = heap.coerce_sloppy_this(this_val);
                if coerced != this_val {
                    self.frames[frame_idx].this_val = coerced;
                    // A generator frame is rebuilt from its generator object on each resume.
                    if let Some(gen_obj) = self.frame_active_gen(frame_idx)
                        && let Some(ExoticObject::Generator(g)) =
                            heap.get_object_exotic_mut(gen_obj)
                    {
                        g.this_val = coerced;
                    }
                }
                Ok(None)
            }
            Instr::Move { dst, src } => {
                self.regs[base + dst as usize] = self.regs[base + src as usize];
                Ok(None)
            }
            Instr::SetGlobal { name, src } => {
                let key = self.prepared.str_ids[name as usize];
                let val = self.regs[base + src as usize];
                let strict = self.prepared.module.functions[proto_id].strict;
                heap.set_global_binding(self, key, val, strict)?;
                Ok(None)
            }
            Instr::InitGlobal { name, src } => {
                let key = self.prepared.str_ids[name as usize];
                let val = self.regs[base + src as usize];
                let strict = self.prepared.module.functions[proto_id].strict;
                heap.init_global_binding(self, key, val, strict)?;
                Ok(None)
            }
            Instr::GetLocalCell { dst, slot } => {
                let uid = self
                    .frame_rare(frame_idx)
                    .expect("local cell without FrameRareData")
                    .local_cells[slot as usize];
                self.regs[base + dst as usize] = heap.get_upvalue(uid);
                Ok(None)
            }
            Instr::SetLocalCell { slot, src } => {
                let uid = self
                    .frame_rare(frame_idx)
                    .expect("local cell without FrameRareData")
                    .local_cells[slot as usize];
                let val = self.regs[base + src as usize];
                heap.set_upvalue(uid, val);
                Ok(None)
            }
            Instr::GetUpval { dst, idx } => {
                let cid = self.frames[frame_idx]
                    .closure_id()
                    .expect("upvalue access inside closure");
                let uid = heap.get_closure(cid).upvalues[idx as usize];
                self.regs[base + dst as usize] = heap.get_upvalue(uid);
                Ok(None)
            }
            Instr::SetUpval { idx, src } => {
                let cid = self.frames[frame_idx]
                    .closure_id()
                    .expect("upvalue write inside closure");
                let uid = heap.get_closure(cid).upvalues[idx as usize];
                let val = self.regs[base + src as usize];
                heap.set_upvalue(uid, val);
                Ok(None)
            }
            Instr::Not { dst, src } => {
                let b = !heap.to_boolean(self.regs[base + src as usize]);
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::StrictEq { dst, lhs, rhs } => {
                let b = heap.strict_eq(
                    self.regs[base + lhs as usize],
                    self.regs[base + rhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::StrictNe { dst, lhs, rhs } => {
                let b = !heap.strict_eq(
                    self.regs[base + lhs as usize],
                    self.regs[base + rhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Eq { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let c = self.regs[base + rhs as usize];
                let b = heap.loose_eq_invoker(self, a, c)?;
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Ne { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let c = self.regs[base + rhs as usize];
                let b = !heap.loose_eq_invoker(self, a, c)?;
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Lt { dst, lhs, rhs }
            | Instr::Le { dst, lhs, rhs }
            | Instr::Gt { dst, lhs, rhs }
            | Instr::Ge { dst, lhs, rhs } => {
                let lhs = self.regs[base + lhs as usize];
                let rhs = self.regs[base + rhs as usize];
                let (a, b) = heap.relational_operands(self, lhs, rhs)?;
                let result = match instr {
                    Instr::Lt { .. } => heap.less_than(a, b),
                    Instr::Le { .. } => heap.less_eq(a, b),
                    Instr::Gt { .. } => heap.greater_than(a, b),
                    Instr::Ge { .. } => heap.greater_eq(a, b),
                    _ => unreachable!(),
                };
                self.regs[base + dst as usize] = JsValue::from_bool(result);
                Ok(None)
            }
            Instr::Jump { target } => {
                self.frames[frame_idx].pc = target;
                Ok(None)
            }
            Instr::JumpIfFalse { cond, target } => {
                if !heap.to_boolean(self.regs[base + cond as usize]) {
                    self.frames[frame_idx].pc = target;
                }
                Ok(None)
            }
            Instr::JumpIfTrue { cond, target } => {
                if heap.to_boolean(self.regs[base + cond as usize]) {
                    self.frames[frame_idx].pc = target;
                }
                Ok(None)
            }
            Instr::JumpIfNullish { val, target } => {
                if self.regs[base + val as usize].is_nullish() {
                    self.frames[frame_idx].pc = target;
                }
                Ok(None)
            }
            Instr::JumpIfNotNullish { val, target } => {
                if !self.regs[base + val as usize].is_nullish() {
                    self.frames[frame_idx].pc = target;
                }
                Ok(None)
            }
            Instr::LtJumpFalse { lhs, rhs, target } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let (a, b) = heap.relational_operands(self, a, b)?;
                if !heap.less_than(a, b) {
                    self.frames[frame_idx].pc = target;
                }
                Ok(None)
            }
            Instr::LeJumpFalse { lhs, rhs, target } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let (a, b) = heap.relational_operands(self, a, b)?;
                if !heap.less_eq(a, b) {
                    self.frames[frame_idx].pc = target;
                }
                Ok(None)
            }
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                let a = self.regs[base + lhs as usize];
                let (a, b) = heap.relational_operands(self, a, JsValue::from_i32(imm as i32))?;
                if !heap.less_than(a, b) {
                    self.frames[frame_idx].pc = target;
                }
                Ok(None)
            }
            Instr::NewObject { dst, cap } => {
                let oid = heap.alloc_object_with_capacity(cap as usize);
                self.regs[base + dst as usize] = JsValue::from_obj_id(oid);
                Ok(None)
            }
            Instr::NewArray { dst, start, count } => {
                let s = base + start as usize;
                let elems = if count == 0 {
                    Vec::new()
                } else {
                    self.regs[s..s + count as usize].to_vec()
                };
                let aid = heap.alloc_array(elems);
                self.regs[base + dst as usize] = JsValue::from_arr_id(aid);
                Ok(None)
            }
            Instr::ArrayPush { arr, val } => {
                if let Some(aid) = self.regs[base + arr as usize].as_arr_id() {
                    let v = self.regs[base + val as usize];
                    heap.charge_array_growth(1)?;
                    heap.get_array_mut(aid).elements.push(v);
                    heap.sync_array_view(aid);
                }
                Ok(None)
            }
            Instr::CallKnown {
                dst,
                proto_id: target_proto,
                args_start,
                argc,
            } => self
                .call_known(
                    heap,
                    target_proto,
                    base + dst as usize,
                    base + args_start as usize,
                    argc as usize,
                )
                .map(|()| None),
            Instr::Call {
                dst,
                callee,
                args_start,
                argc,
            } => {
                let callee_val = self.regs[base + callee as usize];
                self.dispatch_call_from_regs(
                    heap,
                    callee_val,
                    JsValue::UNDEFINED,
                    base + args_start as usize,
                    argc as usize,
                    base + dst as usize,
                    None,
                )
                .map(|()| None)
            }
            Instr::CallMethod {
                dst,
                obj,
                key,
                args_start,
                argc,
                ic,
            } => self
                .exec_call_method(heap, proto_id, base, dst, obj, key, args_start, argc, ic)
                .map(|()| None),
            Instr::Construct {
                dst,
                callee,
                args_start,
                argc,
            } => self
                .exec_construct(heap, base, dst, callee, args_start, argc)
                .map(|()| None),
            Instr::Return { val } => {
                let ret_val = self.regs[base + val as usize];
                self.finish_return_orig(heap, ret_val, min_depth)
            }
            Instr::GetGlobal { .. }
            | Instr::GetGlobalOrUndef { .. }
            | Instr::Add { .. }
            | Instr::AddIntImm { .. }
            | Instr::Sub { .. }
            | Instr::SubIntImm { .. }
            | Instr::Mul { .. }
            | Instr::Div { .. }
            | Instr::Rem { .. }
            | Instr::Neg { .. }
            | Instr::BitNot { .. }
            | Instr::BitAnd { .. }
            | Instr::BitOr { .. }
            | Instr::BitXor { .. }
            | Instr::Shl { .. }
            | Instr::Shr { .. }
            | Instr::Ushr { .. }
            | Instr::Inc { .. }
            | Instr::Dec { .. }
            | Instr::ToNumber { .. }
            | Instr::ToNumeric { .. }
            | Instr::ToString { .. }
            | Instr::GetProp { .. }
            | Instr::SetProp { .. }
            | Instr::GetElem { .. }
            | Instr::SetElem { .. }
            | Instr::DefineOwnProp { .. }
            | Instr::MakeClosure { .. }
            | Instr::CallWithThis { .. } => self
                .exec_slow_instr(heap, frame_idx, proto_id, base, instr)
                .map(|()| None),
            _ => self.exec_cold_instr(heap, frame_idx, proto_id, base, instr),
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_construct_slow(
        &mut self,
        heap: &mut Heap,
        base: usize,
        dst: u16,
        callee_val: JsValue,
        args_start: u16,
        argc: u16,
    ) -> JsResult<()> {
        if let Some(nid) = callee_val.as_native_fn_id()
            && !heap.native_fn(nid).is_constructor
        {
            return Err(not_a_constructor(heap, nid));
        }
        if let Some(oid) = callee_val.as_obj_id()
            && matches!(
                heap.get_object(oid).exotic(),
                Some(ExoticObject::Proxy(_) | ExoticObject::BoundFunction(_))
            )
        {
            let call_args: SmallVec<[JsValue; 8]> = self.regs
                [base + args_start as usize..base + args_start as usize + argc as usize]
                .iter()
                .copied()
                .collect();
            self.construct_value_with_new_target(heap, callee_val, &call_args, callee_val)
                .map(|v| {
                    self.regs[base + dst as usize] = v;
                })
        } else if let Some(oid) = callee_val.as_obj_id()
            && (matches!(
                heap.get_object(oid).exotic(),
                Some(
                    ExoticObject::PromiseResolver { .. }
                        | ExoticObject::BoundNative {
                            is_constructor: false,
                            ..
                        }
                )
            ) || heap
                .native_call_slots(oid)
                .is_some_and(|slots| !slots.is_constructor))
        {
            Err(JsError::type_error("Target is not a constructor"))
        } else if let Some(oid) = callee_val.as_obj_id()
            && let Some(nid) = heap
                .native_call_slots(oid)
                .and_then(|slots| slots.construct)
        {
            self.dispatch_call_from_regs(
                heap,
                JsValue::from_native_fn_id(nid),
                JsValue::UNDEFINED,
                base + args_start as usize,
                argc as usize,
                base + dst as usize,
                None,
            )
        } else {
            // Built-in constructors like `new Array(n)`, `new Map()`, `new Set()`, `new Error(msg)`
            self.dispatch_call_from_regs(
                heap,
                callee_val,
                JsValue::UNDEFINED,
                base + args_start as usize,
                argc as usize,
                base + dst as usize,
                None,
            )
        }
    }

    /// Calls the top-level function declaration `proto_id` of a script by its name. When the
    /// global binding of the name no longer holds the function, because a `var` declaration,
    /// a write through the global object, or `eval` replaced it, calls the current value of
    /// the binding instead.
    fn call_known(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        dst_idx: usize,
        args_start: usize,
        argc: usize,
    ) -> JsResult<()> {
        if self.prepared.known_function_bound(heap, proto_id) {
            return self.push_frame_from_regs(
                heap,
                proto_id,
                None,
                JsValue::UNDEFINED,
                args_start,
                argc,
                Some(dst_idx),
                None,
                None,
            );
        }
        let name = self.prepared.module.functions[proto_id as usize].name_str;
        let Some(callee) = self.load_global(heap, name)? else {
            let name = heap.get_str(self.prepared.str_ids[name as usize]);
            return Err(JsError::reference_error(format!("{name} is not defined")));
        };
        self.dispatch_call_from_regs(
            heap,
            callee,
            JsValue::UNDEFINED,
            args_start,
            argc,
            dst_idx,
            None,
        )
    }

    /// Reads the global binding named by string `name` of the current module, and caches
    /// its value when reading it runs no code. Returns `None` when no global binding has
    /// the name.
    fn load_global(&mut self, heap: &mut Heap, name: u32) -> JsResult<Option<JsValue>> {
        let idx = name as usize;
        let ver = heap.globals_version;
        let key = self.prepared.str_ids[idx];
        if let Some(v) = heap.global_binding_cacheable(key) {
            self.prepared.global_cache[idx] = GlobalCacheEntry {
                version: ver,
                value: v,
            };
            return Ok(Some(v));
        }
        heap.get_global_binding(self, key)
    }

    /// Runs `Instr::DeclareGlobals` for the declarations in string `decls` of the current
    /// module.
    pub fn declare_globals(&mut self, heap: &mut Heap, decls: u32) -> JsResult<()> {
        let encoded = heap.get_str(self.prepared.str_ids[decls as usize]);
        let decls = GlobalDeclarations::decode(encoded);
        let mut intern_all =
            |names: &[String]| names.iter().map(|n| heap.intern(n)).collect::<Vec<_>>();
        let functions = intern_all(&decls.functions);
        let vars = intern_all(&decls.vars);
        let annex_b_functions = intern_all(&decls.annex_b_functions);
        let lexical: Vec<_> = decls
            .lexical
            .iter()
            .map(|(n, is_const)| (heap.intern(n), *is_const))
            .collect();
        heap.declare_global_bindings(GlobalDeclarationNames {
            eval: decls.eval,
            lexical: &lexical,
            functions: &functions,
            vars: &vars,
            annex_b_functions: &annex_b_functions,
        })
    }

    /// Finishes an assignment to the property `key` that `[[Set]]` rejected: strict mode
    /// code throws a `TypeError`, and other code ignores the failure (ECMA-262 PutValue).
    #[cold]
    #[inline(never)]
    /// Evaluates `HasBinding(key)` of an object environment record whose `withEnvironment`
    /// flag is true and whose binding object is `obj` (ECMA-262 9.1.1.2.1).
    fn with_has_binding(&mut self, heap: &mut Heap, obj: JsValue, key: StrId) -> JsResult<bool> {
        if !heap.has_property_invoker(self, obj, JsValue::from_str_id(key))? {
            return Ok(false);
        }
        let unscopables_key = PropKey::Sym(heap.well_known_symbols.unscopables);
        let unscopables = heap.get_prop_key_invoker(self, obj, unscopables_key)?;
        if unscopables.is_object_like() {
            let blocked = heap.get_prop_key_invoker(self, unscopables, PropKey::Str(key))?;
            return Ok(!heap.to_boolean(blocked));
        }
        Ok(true)
    }

    fn failed_assignment(&self, heap: &Heap, proto_id: usize, key: PropKey) -> JsResult<()> {
        if self.prepared.module.functions[proto_id].strict {
            return Err(heap.failed_assignment_error(key));
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_slow_instr(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        proto_id: usize,
        base: usize,
        instr: Instr,
    ) -> JsResult<()> {
        match instr {
            Instr::GetGlobal { dst, name } => {
                let val = self.load_global(heap, name)?;
                match val {
                    Some(v) => {
                        self.regs[base + dst as usize] = v;
                        Ok(())
                    }
                    None => {
                        cold_path();
                        let key = self.prepared.str_ids[name as usize];
                        Err(JsError::reference_error(format!(
                            "{} is not defined",
                            heap.get_str(key)
                        )))
                    }
                }
            }
            Instr::GetGlobalOrUndef { dst, name } => {
                let val = self.load_global(heap, name)?;
                self.regs[base + dst as usize] = val.unwrap_or(JsValue::UNDEFINED);
                Ok(())
            }
            Instr::GetUpval { dst, idx } => {
                let cid = self.frames[frame_idx]
                    .closure_id()
                    .expect("upvalue access inside closure");
                let uid = heap.get_closure(cid).upvalues[idx as usize];
                self.regs[base + dst as usize] = heap.get_upvalue(uid);
                Ok(())
            }
            Instr::Add { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.add_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::AddIntImm { dst, lhs, imm } => {
                let a = self.regs[base + lhs as usize];
                let v = heap.add_checked(self, a, JsValue::from_i32(imm as i32))?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Sub { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.sub_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::SubIntImm { dst, lhs, imm } => {
                let a = self.regs[base + lhs as usize];
                let v = heap.sub_checked(self, a, JsValue::from_i32(imm as i32))?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Mul { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.mul_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Div { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.div_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Rem { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.rem_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Neg { dst, src } => {
                let v = self.regs[base + src as usize];
                let res = heap.neg_checked(self, v)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::BitNot { dst, src } => {
                let v = self.regs[base + src as usize];
                let res = heap.bit_not_checked(self, v)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::BitAnd { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 0, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::BitOr { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 1, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::BitXor { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 2, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::Shl { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 3, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::Shr { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 4, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::Ushr { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 5, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::Inc { reg } => {
                let v = self.regs[base + reg as usize];
                let res = heap.inc_checked(self, v)?;
                self.regs[base + reg as usize] = res;
                Ok(())
            }
            Instr::Dec { reg } => {
                let v = self.regs[base + reg as usize];
                let res = heap.dec_checked(self, v)?;
                self.regs[base + reg as usize] = res;
                Ok(())
            }
            Instr::ToNumber { dst, src } => {
                let v = self.regs[base + src as usize];
                let n = heap.to_number_checked(self, v)?;
                self.regs[base + dst as usize] = JsValue::from_number(n);
                Ok(())
            }
            Instr::ToNumeric { dst, src } => {
                let v = self.regs[base + src as usize];
                let n = heap.to_numeric(self, v)?;
                self.regs[base + dst as usize] = n;
                Ok(())
            }
            Instr::ToString { dst, src } => {
                let v = self.regs[base + src as usize];
                let sid = heap.to_string_checked(self, v)?;
                self.regs[base + dst as usize] = JsValue::from_str_id(sid);
                Ok(())
            }
            Instr::GetProp { dst, obj, key, ic } => {
                let target = self.regs[base + obj as usize];
                let key_id = self.prepared.str_ids[key as usize];
                if let Some(oid) = target.as_obj_id() {
                    let ic_idx = ic as usize;
                    let mut ic_val = ShapeIc::new();
                    let res = heap.get_property_ic_invoker(self, target, key_id, &mut ic_val);
                    if res.is_ok() {
                        self.prepared.vm_ics[proto_id][ic_idx]
                            .update_read(heap, oid, key_id, &ic_val);
                    }
                    let v = res?;
                    self.regs[base + dst as usize] = v;
                    Ok(())
                } else {
                    let v = heap.get_prop_key_invoker(self, target, PropKey::Str(key_id))?;
                    self.regs[base + dst as usize] = v;
                    Ok(())
                }
            }
            Instr::SetProp { obj, key, val, ic } => {
                let target = self.regs[base + obj as usize];
                let v = self.regs[base + val as usize];
                let ic_idx = ic as usize;
                let mut ic_val = ShapeIc::new();
                let key_id = self.prepared.str_ids[key as usize];
                let pre_state = target.as_obj_id().and_then(|oid| {
                    let obj = heap.get_object(oid);
                    obj.is_fast_shape().then_some((oid, obj.shape_id))
                });
                if !heap.set_property_ic_invoker(self, target, key_id, v, &mut ic_val)? {
                    return self.failed_assignment(heap, proto_id, PropKey::Str(key_id));
                }
                if let Some((oid, from_shape)) = pre_state {
                    self.prepared.vm_ics[proto_id][ic_idx]
                        .update_write(heap, oid, from_shape, key_id, &ic_val);
                }
                Ok(())
            }
            Instr::GetElem { dst, obj, key } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                let v = heap.get_element_invoker(self, target, k)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::SetElem { obj, key, val } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                let v = self.regs[base + val as usize];
                if !heap.set_element_invoker(self, target, k, v)? {
                    cold_path();
                    if self.prepared.module.functions[proto_id].strict {
                        return Err(heap.failed_assignment_error_val(k));
                    }
                }
                Ok(())
            }
            Instr::DefineOwnProp { obj, key, val } => {
                let target = self.regs[base + obj as usize];
                let v = self.regs[base + val as usize];
                let key_id = self.prepared.str_ids[key as usize];
                heap.create_data_property_str(self, target, key_id, v)
            }
            Instr::MakeClosure {
                dst,
                proto_id: child_id,
            } => {
                let child = &self.prepared.module.functions[child_id as usize];
                let mut upvalues = SmallVec::with_capacity(child.upvalues.len());
                for uv in &child.upvalues {
                    let uid = if uv.is_local {
                        self.frame_rare(frame_idx)
                            .expect("local cell without FrameRareData")
                            .local_cells[uv.index as usize]
                    } else {
                        let cur_cl = self.frames[frame_idx]
                            .closure_id()
                            .expect("forwarding upvalue inside closure");
                        heap.get_closure(cur_cl).upvalues[uv.index as usize]
                    };
                    upvalues.push(uid);
                }
                let bound_this = if child.is_arrow {
                    Some(self.frames[frame_idx].this_val)
                } else {
                    None
                };
                // An arrow function uses the [[HomeObject]] of the enclosing function for `super`.
                let home_object = if child.is_arrow {
                    self.frames[frame_idx]
                        .closure_id()
                        .and_then(|fid| heap.get_closure(fid).home_object)
                } else {
                    None
                };
                let module_exports = self.frame_module_exports(frame_idx);
                let (is_constructor, has_prototype, generator) = JsClosure::kind_fields(
                    child.is_arrow,
                    child.is_generator,
                    child.is_async,
                    child.is_method,
                );
                let fid = heap.alloc_closure(JsClosure {
                    proto_id: child_id,
                    upvalues,
                    name: self.prepared.str_ids[child.name_str as usize],
                    name_slot: FnNameSlot::Builtin,
                    length_slot: FnNameSlot::Builtin,
                    arity: child.length,
                    prototype: None,
                    prototype_value: None,
                    prototype_writable: true,
                    bound_this,
                    is_arrow: child.is_arrow,
                    is_constructor,
                    is_class_constructor: child.is_class_constructor,
                    has_prototype,
                    generator,
                    extra_props: None,
                    home_object,
                    proto_override: heap.intrinsic_function_proto(generator, child.is_async),
                    is_derived: false,
                    field_init: None,
                    module_exports,
                });
                self.regs[base + dst as usize] = JsValue::from_func_id(fid);
                Ok(())
            }
            Instr::CallWithThis {
                dst,
                callee,
                this_reg,
                args_start,
                argc,
            } => {
                let callee_val = self.regs[base + callee as usize];
                let recv = self.regs[base + this_reg as usize];
                self.dispatch_call_from_regs(
                    heap,
                    callee_val,
                    recv,
                    base + args_start as usize,
                    argc as usize,
                    base + dst as usize,
                    None,
                )
            }
            _ => unreachable!("unexpected instruction routed to exec_slow_instr: {instr:?}"),
        }
    }

    /// Runs `Await(val)`: suspends the active async function or generator. A module body with
    /// a top-level `await` runs as an async function, so no other frame reaches this path.
    fn exec_await(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        base: usize,
        dst: u16,
        val: u16,
    ) -> JsResult<Option<FrameOutcome>> {
        let awaited = self.regs[base + val as usize];
        if self.frame_active_gen(frame_idx).is_some() {
            let (finished, rare) = self.pop_frame_with_rare();
            let saved_regs = self.regs[finished.base as usize..self.regs_top].to_vec();
            self.regs_top = finished.base as usize;
            if let Some(rare) = rare
                && let Some(gen_obj) = rare.active_gen
                && let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj)
            {
                g.regs = saved_regs;
                g.pc = finished.pc as usize;
                g.local_cells = rare.local_cells;
                g.arguments_obj = rare.arguments_obj;
                g.yield_dst = dst;
                g.status = GeneratorStatus::SuspendedAwait;
            }
            Ok(Some(FrameOutcome::Awaited(awaited)))
        } else {
            // A module body with a top-level `await` runs as an async function.
            Err(JsError::syntax_error(
                "await is only valid in async functions",
            ))
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_cold_instr(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        proto_id: usize,
        base: usize,
        instr: Instr,
    ) -> JsResult<Option<FrameOutcome>> {
        match instr {
            Instr::DirectEval {
                dst,
                callee,
                args_start,
                argc,
                ctx,
            } => {
                let callee_val = self.regs[base + callee as usize];
                let ctx = self.direct_eval_context(heap, ctx);
                // The first argument is the environment closure of the call site.
                let skip = u16::from(!ctx.bindings.is_empty());
                let args_start = args_start + skip;
                let argc = argc - skip;
                if !heap.is_intrinsic_eval(callee_val) {
                    return self
                        .dispatch_call_from_regs(
                            heap,
                            callee_val,
                            JsValue::UNDEFINED,
                            base + args_start as usize,
                            argc as usize,
                            base + dst as usize,
                            None,
                        )
                        .map(|()| None);
                }
                let arg = if argc == 0 {
                    JsValue::UNDEFINED
                } else {
                    self.regs[base + args_start as usize]
                };
                let env = (skip != 0).then(|| self.regs[base + args_start as usize - 1]);
                // An uninitialized `this` of a derived constructor is not passed on.
                let this_val = match self.frames[frame_idx].this_val {
                    v if v.is_empty() => JsValue::UNDEFINED,
                    v => v,
                };
                let result = self.perform_direct_eval(heap, arg, &ctx, env, this_val)?;
                self.regs[base + dst as usize] = result;
                Ok(None)
            }
            Instr::ReboxLocalCell { slot } => {
                let cells = &mut self.ensure_top_frame_rare(frame_idx).local_cells;
                let old_uid = cells[slot as usize];
                let val = heap.get_upvalue(old_uid);
                let new_uid = heap.alloc_upvalue(val);
                cells[slot as usize] = new_uid;
                Ok(None)
            }
            Instr::LoadNewTarget { dst } => {
                self.regs[base + dst as usize] = self.frame_new_target(frame_idx);
                Ok(None)
            }
            Instr::LoadArguments { dst } => {
                let obj = match self.frame_rare(frame_idx).and_then(|r| r.arguments_obj) {
                    Some(id) => id,
                    None => {
                        let proto = &self.prepared.module.functions[proto_id];
                        let closure_id = self.frames[frame_idx].closure_id();
                        let id = alloc_arguments_obj(
                            heap,
                            proto,
                            self.arguments_callee(heap, proto, closure_id),
                            &[],
                            &[],
                        );
                        self.ensure_top_frame_rare(frame_idx).arguments_obj = Some(id);
                        id
                    }
                };
                self.regs[base + dst as usize] = JsValue::from_obj_id(obj);
                Ok(None)
            }
            Instr::Pow { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                heap.pow_checked(self, a, b).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::TypeOf { dst, src } => {
                let v = self.regs[base + src as usize];
                let tag = if heap.is_callable_val(v) {
                    "function"
                } else {
                    v.typeof_str()
                };
                let sid = heap.intern(tag);
                self.regs[base + dst as usize] = JsValue::from_str_id(sid);
                Ok(None)
            }
            Instr::In { dst, lhs, rhs } => {
                let target = self.regs[base + rhs as usize];
                let key = self.regs[base + lhs as usize];
                heap.has_property_invoker(self, target, key).map(|res| {
                    self.regs[base + dst as usize] = JsValue::from_bool(res);
                    None
                })
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                heap.instance_of_invoker(self, a, b).map(|res| {
                    self.regs[base + dst as usize] = JsValue::from_bool(res);
                    None
                })
            }
            Instr::ArraySpread { arr, src } => {
                let src_val = self.regs[base + src as usize];
                if let Some(dst_aid) = self.regs[base + arr as usize].as_arr_id() {
                    match heap.collect_iterable(self, src_val) {
                        Ok(items) => {
                            heap.get_array_mut(dst_aid)
                                .elements
                                .extend_from_slice(&items);
                            heap.sync_array_view(dst_aid);
                            Ok(None)
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(None)
                }
            }
            Instr::ObjectSpread { obj, src } => {
                if let Some(dst_oid) = self.regs[base + obj as usize].as_obj_id() {
                    let src_val = self.regs[base + src as usize];
                    heap.copy_data_properties(self, dst_oid, src_val)
                        .map(|()| None)
                } else {
                    Ok(None)
                }
            }
            Instr::ObjectRest { dst, src, excluded } => {
                let src_val = self.regs[base + src as usize];
                let excluded_keys: Vec<sje_runtime::PropKey> =
                    match self.regs[base + excluded as usize].as_arr_id() {
                        Some(aid) => heap
                            .get_array(aid)
                            .elements
                            .clone()
                            .into_iter()
                            .filter_map(|k| {
                                if let Some(sym) = k.as_sym_id() {
                                    Some(sje_runtime::PropKey::Sym(sym))
                                } else {
                                    k.as_str_id()
                                        .map(|s| sje_runtime::PropKey::Str(heap.intern_str_id(s)))
                                }
                            })
                            .collect(),
                        None => Vec::new(),
                    };
                let oid = heap.alloc_object_with_capacity(0);
                self.regs[base + dst as usize] = JsValue::from_obj_id(oid);
                heap.copy_data_properties_excluding(self, oid, src_val, &excluded_keys)
                    .map(|()| None)
            }
            Instr::DefineDataProp { obj, key, val } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                let v = self.regs[base + val as usize];
                heap.to_prop_key_invoker(self, k)
                    .and_then(|pkey| heap.create_data_property(self, target, pkey, v))
                    .map(|()| None)
            }
            Instr::ToPropKey { dst, src } => {
                let v = self.regs[base + src as usize];
                heap.to_prop_key_invoker(self, v).map(|pkey| {
                    let out = match pkey {
                        sje_runtime::PropKey::Str(s) => JsValue::from_str_id(s),
                        sje_runtime::PropKey::Sym(s) => JsValue::from_sym_id(s),
                    };
                    self.regs[base + dst as usize] = out;
                    None
                })
            }
            Instr::ToElemKey { obj, key } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                heap.to_elem_key_invoker(self, target, k).map(|k| {
                    self.regs[base + key as usize] = k;
                    None
                })
            }
            Instr::DeleteElem { dst, obj, key } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                let ok = heap.delete_element_invoker(self, target, k)?;
                if !ok && self.prepared.module.functions[proto_id].strict {
                    return Err(heap.failed_delete_error_val(k));
                }
                self.regs[base + dst as usize] = JsValue::from_bool(ok);
                Ok(None)
            }
            Instr::ObjectKeys { dst, obj } => {
                let target = self.regs[base + obj as usize];
                heap.for_in_keys(self, target).map(|(aid, _)| {
                    self.regs[base + dst as usize] = JsValue::from_arr_id(aid);
                    None
                })
            }
            Instr::ForInHas {
                state,
                obj,
                key,
                idx,
            } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                let i = self.regs[base + idx as usize];
                let s = self.regs[base + state as usize];
                let next = match heap.for_in_has(s, target, k, i) {
                    Some(next) => next,
                    None => heap.for_in_has_proxy(self, target, k)?,
                };
                self.regs[base + state as usize] = next;
                Ok(None)
            }
            Instr::SetProto { obj, proto } => {
                let proto = self.regs[base + proto as usize];
                if let Some(oid) = self.regs[base + obj as usize].as_obj_id()
                    && (proto.is_null() || proto.is_object_like())
                {
                    heap.set_object_prototype_value(oid, proto);
                }
                Ok(None)
            }
            Instr::DefineAccessor {
                obj,
                key,
                func,
                is_setter,
            } => {
                let target = self.regs[base + obj as usize];
                let k_val = self.regs[base + key as usize];
                let fn_val = self.regs[base + func as usize];
                let pkey = heap.to_prop_key(k_val);
                heap.define_accessor_val(target, pkey, fn_val, is_setter);
                Ok(None)
            }
            Instr::FreezeObject { obj } => {
                let v = self.regs[base + obj as usize];
                if let Some(oid) = v.as_obj_id() {
                    heap.object_freeze(oid);
                } else if let Some(aid) = v.as_arr_id() {
                    heap.array_freeze(aid);
                }
                Ok(None)
            }
            Instr::GetTemplateObject { dst, site_id } => {
                let cached = self.prepared.template_cache[site_id as usize];
                if cached != JsValue::EMPTY {
                    self.regs[base + dst as usize] = cached;
                    Ok(None)
                } else {
                    let (cooked_ids, raw_ids) =
                        &self.prepared.module.template_sites[site_id as usize];
                    let cooked_elems: Vec<JsValue> = cooked_ids
                        .iter()
                        .map(|&idx| JsValue::from_str_id(self.prepared.str_ids[idx as usize]))
                        .collect();
                    let raw_elems: Vec<JsValue> = raw_ids
                        .iter()
                        .map(|&idx| JsValue::from_str_id(self.prepared.str_ids[idx as usize]))
                        .collect();
                    let raw_aid = heap.alloc_array(raw_elems);
                    let raw_val = JsValue::from_arr_id(raw_aid);
                    let cooked_aid = heap.alloc_array(cooked_elems);
                    let cooked_val = JsValue::from_arr_id(cooked_aid);
                    let raw_key = heap.intern("raw");
                    let extra = heap.alloc_object();
                    heap.get_array_mut(cooked_aid).extra_props = Some(extra);
                    heap.object_define_own_property(
                        extra,
                        PropKey::Str(raw_key),
                        Some(raw_val),
                        Some(false),
                        None,
                        None,
                        Some(false),
                        Some(false),
                    )?;
                    heap.array_freeze(raw_aid);
                    heap.array_freeze(cooked_aid);
                    self.prepared.template_cache[site_id as usize] = cooked_val;
                    self.regs[base + dst as usize] = cooked_val;
                    Ok(None)
                }
            }
            Instr::SetHomeObject { func, home } => {
                if let Some(fid) = self.regs[base + func as usize].as_func_id() {
                    heap.get_closure_mut(fid).home_object = Some(self.regs[base + home as usize]);
                }
                Ok(None)
            }
            Instr::SetSuperCtor { func, super_ctor } => {
                if let Some(fid) = self.regs[base + func as usize].as_func_id() {
                    // ECMA-262 ClassDefinitionEvaluation: the constructor of a derived
                    // class inherits from the superclass, or from
                    // `%Function.prototype%` for `extends null`.
                    let sc = self.regs[base + super_ctor as usize];
                    if !sc.is_null() && !heap.is_constructor_val(sc) {
                        cold_path();
                        return Err(JsError::type_error(format!(
                            "Class extends value {} is not a constructor or null",
                            heap.value_to_string(sc)
                        )));
                    }
                    let cl = heap.get_closure_mut(fid);
                    cl.is_derived = true;
                    if sc.is_object_like() {
                        heap.set_function_proto(JsValue::from_func_id(fid), sc);
                    }
                }
                Ok(None)
            }
            Instr::SetFieldInit { func, init_fn } => {
                if let Some(fid) = self.regs[base + func as usize].as_func_id() {
                    let fi = self.regs[base + init_fn as usize];
                    heap.get_closure_mut(fid).field_init = Some(fi);
                }
                Ok(None)
            }
            Instr::DefineMethod {
                obj,
                key,
                func,
                kind,
            } => {
                let target = self.regs[base + obj as usize];
                let pkey = heap.to_prop_key(self.regs[base + key as usize]);
                let fn_val = self.regs[base + func as usize];
                let kind = match kind {
                    METHOD_KIND_GET => MethodKind::Getter,
                    METHOD_KIND_SET => MethodKind::Setter,
                    _ => MethodKind::Method,
                };
                heap.define_method_property(target, pkey, fn_val, kind)
                    .map(|()| None)
            }
            Instr::SetFunctionName { func, key, prefix } => {
                let func_val = self.regs[base + func as usize];
                let key_val = self.regs[base + key as usize];
                let prefix = match prefix {
                    FN_NAME_PREFIX_GET => Some("get"),
                    FN_NAME_PREFIX_SET => Some("set"),
                    _ => None,
                };
                heap.set_function_name(func_val, key_val, prefix);
                Ok(None)
            }
            Instr::SuperCall {
                dst,
                args_start,
                argc,
            } => self
                .eval_super_call(heap, frame_idx, base, args_start, argc)
                .map(|val| {
                    self.regs[base + dst as usize] = val;
                    None
                }),
            Instr::SuperCallFrom {
                dst,
                func,
                args_start,
                argc,
            } => {
                let func_val = self.regs[base + func as usize];
                let new_target = self.regs[base + func as usize + 1];
                self.eval_super_call_from(
                    heap, frame_idx, func_val, new_target, base, args_start, argc,
                )
                .map(|val| {
                    self.regs[base + dst as usize] = val;
                    None
                })
            }
            Instr::GetSuperProp { dst, key } => {
                let key_id = self.prepared.str_ids[key as usize];
                self.eval_super_get(heap, frame_idx, JsValue::from_str_id(key_id))
                    .map(|v| {
                        self.regs[base + dst as usize] = v;
                        None
                    })
            }
            Instr::GetSuperElem { dst, key } => {
                let k_val = self.regs[base + key as usize];
                self.eval_super_get(heap, frame_idx, k_val).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::GetSuperBase { dst } => self.super_base(heap, frame_idx).map(|b| {
                self.regs[base + dst as usize] = b.unwrap_or(JsValue::UNDEFINED);
                None
            }),
            Instr::GetSuperRef {
                dst,
                base: base_reg,
                key,
            } => {
                let b = self.regs[base + base_reg as usize];
                let k = self.regs[base + key as usize];
                self.eval_super_ref(heap, frame_idx, b, k, None).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::SetSuperRef {
                base: base_reg,
                key,
                val,
                strict,
            } => {
                let b = self.regs[base + base_reg as usize];
                let k = self.regs[base + key as usize];
                let v = self.regs[base + val as usize];
                self.eval_super_ref(heap, frame_idx, b, k, Some((v, strict != 0)))
                    .map(|_| None)
            }
            Instr::AllocPrivateBrand { dst } => {
                let brand = heap.alloc_private_brand();
                self.regs[base + dst as usize] = JsValue::from_i32(brand as i32);
                Ok(None)
            }
            Instr::DefinePrivate {
                obj,
                brand,
                slot_id,
                val,
                kind,
            } => {
                let target = self.regs[base + obj as usize];
                let v = self.regs[base + val as usize];
                let brand_id = self.regs[base + brand as usize].as_i32().unwrap_or(0) as u32;
                let key = ((brand_id as u64) << 32) | (slot_id as u64);
                let res = match kind {
                    0 => heap.define_private_slot(target, key, PrivateSlot::Data(v)),
                    1 => heap.define_private_slot(target, key, PrivateSlot::Method(v)),
                    2 => heap.define_private_accessor(target, key, v, false),
                    _ => heap.define_private_accessor(target, key, v, true),
                };
                res.map(|()| None)
            }
            Instr::GetPrivate {
                dst,
                obj,
                brand,
                slot_id,
            } => {
                let target = self.regs[base + obj as usize];
                let brand_id = self.regs[base + brand as usize].as_i32().unwrap_or(0) as u32;
                let key = ((brand_id as u64) << 32) | (slot_id as u64);
                heap.get_private_slot(self, target, key).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::SetPrivate {
                obj,
                brand,
                slot_id,
                val,
            } => {
                let target = self.regs[base + obj as usize];
                let v = self.regs[base + val as usize];
                let brand_id = self.regs[base + brand as usize].as_i32().unwrap_or(0) as u32;
                let key = ((brand_id as u64) << 32) | (slot_id as u64);
                heap.set_private_slot(self, target, key, v).map(|()| None)
            }
            Instr::HasPrivate {
                dst,
                obj,
                brand,
                slot_id,
            } => {
                let target = self.regs[base + obj as usize];
                let brand_id = self.regs[base + brand as usize].as_i32().unwrap_or(0) as u32;
                let key = ((brand_id as u64) << 32) | (slot_id as u64);
                heap.has_private_slot(target, key).map(|b| {
                    self.regs[base + dst as usize] = JsValue::from_bool(b);
                    None
                })
            }
            Instr::EnterWith { obj } => {
                let v = self.regs[base + obj as usize];
                heap.to_object(v).map(|o| {
                    self.regs[base + obj as usize] = o;
                    None
                })
            }
            Instr::ResolveWith {
                dst,
                name,
                objs,
                count,
            } => {
                let key_id = self.prepared.str_ids[name as usize];
                let mut found = JsValue::UNDEFINED;
                for i in 0..count {
                    let obj = self.regs[base + (objs + i) as usize];
                    if self.with_has_binding(heap, obj, key_id)? {
                        found = obj;
                        break;
                    }
                }
                self.regs[base + dst as usize] = found;
                Ok(None)
            }
            Instr::GetWithBinding { dst, obj, name } => {
                let key_id = self.prepared.str_ids[name as usize];
                let obj = self.regs[base + obj as usize];
                let val = if heap.has_property_invoker(self, obj, JsValue::from_str_id(key_id))? {
                    heap.get_prop_key_invoker(self, obj, PropKey::Str(key_id))?
                } else if self.prepared.module.functions[proto_id].strict {
                    return Err(JsError::reference_error(format!(
                        "{} is not defined",
                        heap.get_str(key_id)
                    )));
                } else {
                    JsValue::UNDEFINED
                };
                self.regs[base + dst as usize] = val;
                Ok(None)
            }
            Instr::SetWithBinding { obj, name, src } => {
                let key_id = self.prepared.str_ids[name as usize];
                let obj = self.regs[base + obj as usize];
                let val = self.regs[base + src as usize];
                let strict = self.prepared.module.functions[proto_id].strict;
                let still_exists =
                    heap.has_property_invoker(self, obj, JsValue::from_str_id(key_id))?;
                if strict && !still_exists {
                    return Err(JsError::reference_error(format!(
                        "{} is not defined",
                        heap.get_str(key_id)
                    )));
                }
                let key = PropKey::Str(key_id);
                // For an ordinary object, follow every step of [[Set]] through the prototype
                // chain: the binding can be gone by now, and a typed array in the chain then
                // ignores a canonical numeric key.
                let done = if obj.as_obj_id().is_some() {
                    heap.ordinary_set(self, obj, key, val, obj)?
                } else {
                    heap.set_prop_key_invoker(self, obj, key, val)?
                };
                if !done {
                    self.failed_assignment(heap, proto_id, key)?;
                }
                Ok(None)
            }
            Instr::AddDisposable { dst, src, is_async } => {
                let value = self.regs[base + src as usize];
                let record = heap.add_disposable_resource(self, value, is_async)?;
                self.regs[base + dst as usize] = record;
                Ok(None)
            }
            Instr::Dispose { reg, is_async } => {
                let record = self.regs[base + reg as usize];
                let result = heap.dispose_resource(self, record)?;
                if !is_async {
                    return Ok(None);
                }
                // An `await using` disposal awaits the result of the dispose method, and
                // a `null` or `undefined` resource still awaits `undefined`.
                self.regs[base + reg as usize] = result;
                self.exec_await(heap, frame_idx, base, reg, reg)
            }
            Instr::MakeSuppressedError {
                dst,
                error,
                suppressed,
            } => {
                let err_val = self.regs[base + error as usize];
                let sup_val = self.regs[base + suppressed as usize];
                self.regs[base + dst as usize] =
                    heap.alloc_suppressed_error(err_val, sup_val, None);
                Ok(None)
            }
            Instr::ThrowTypeError { msg } => {
                let text = heap.get_str(self.prepared.str_ids[msg as usize]).to_owned();
                Err(JsError::type_error(text))
            }
            Instr::NewDecoratorContext {
                dst,
                name,
                inits,
                kind,
            } => {
                let decorator_kind = match kind & !DECORATOR_FLAG_STATIC {
                    DECORATOR_KIND_METHOD => DecoratorKind::Method,
                    DECORATOR_KIND_GETTER => DecoratorKind::Getter,
                    DECORATOR_KIND_SETTER => DecoratorKind::Setter,
                    DECORATOR_KIND_FIELD => DecoratorKind::Field,
                    DECORATOR_KIND_ACCESSOR => DecoratorKind::Accessor,
                    _ => DecoratorKind::Class,
                };
                let name_val = self.regs[base + name as usize];
                let inits_val = self.regs[base + inits as usize];
                heap.new_decorator_context(
                    self,
                    decorator_kind,
                    kind & DECORATOR_FLAG_STATIC != 0,
                    name_val,
                    inits_val,
                )
                .map(|ctx| {
                    self.regs[base + dst as usize] = ctx;
                    None
                })
            }
            Instr::CloseDecoratorContext { ctx } => {
                let ctx_val = self.regs[base + ctx as usize];
                heap.close_decorator_context(ctx_val);
                Ok(None)
            }
            Instr::RunInitializers {
                list,
                this_reg,
                val,
                chain,
            } => {
                let list_val = self.regs[base + list as usize];
                let this_val = self.regs[base + this_reg as usize];
                let value = self.regs[base + val as usize];
                heap.run_decorator_initializers(self, list_val, this_val, value, chain != 0)
                    .map(|res| {
                        self.regs[base + val as usize] = res;
                        None
                    })
            }
            Instr::DeclareGlobals { decls } => {
                self.declare_globals(heap, decls)?;
                Ok(None)
            }
            Instr::DeleteGlobal { dst, name } => {
                let key = self.prepared.str_ids[name as usize];
                let deleted = heap.delete_global_binding(self, key)?;
                self.regs[base + dst as usize] = JsValue::from_bool(deleted);
                Ok(None)
            }
            Instr::ThrowReferenceError { msg } => {
                let text = heap.get_str(self.prepared.str_ids[msg as usize]).to_owned();
                Err(JsError::reference_error(text))
            }
            Instr::LoadEmpty { dst } => {
                self.regs[base + dst as usize] = JsValue::EMPTY;
                Ok(None)
            }
            Instr::CheckTdz { src, name } => {
                if self.regs[base + src as usize].is_empty() {
                    let name = heap.get_str(self.prepared.str_ids[name as usize]);
                    return Err(JsError::reference_error(format!(
                        "Cannot access '{name}' before initialization"
                    )));
                }
                Ok(None)
            }
            Instr::CallSpread {
                dst,
                callee,
                this_reg,
                args_arr,
            } => {
                let callee_val = self.regs[base + callee as usize];
                let recv = self.regs[base + this_reg as usize];
                let args = match self.regs[base + args_arr as usize].as_arr_id() {
                    Some(aid) => heap.get_array(aid).elements.clone(),
                    None => Vec::new(),
                };
                self.invoke(heap, callee_val, recv, &args).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::ConstructSpread {
                dst,
                callee,
                args_arr,
            } => {
                let callee_val = self.regs[base + callee as usize];
                let args = match self.regs[base + args_arr as usize].as_arr_id() {
                    Some(aid) => heap.get_array(aid).elements.clone(),
                    None => Vec::new(),
                };
                self.construct_value(heap, callee_val, &args).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::Throw { val } => Err(JsError::Thrown(self.regs[base + val as usize])),
            Instr::GetIterator { dst, src, is_async } => {
                let v = self.regs[base + src as usize];
                heap.get_iterator(self, v, is_async).map(|it| {
                    self.regs[base + dst as usize] = it;
                    None
                })
            }
            Instr::IterStep {
                dst_val,
                dst_done,
                iter,
            } => {
                let it = self.regs[base + iter as usize];
                heap.iterator_step(self, it).map(|(v, done)| {
                    self.regs[base + dst_val as usize] = v;
                    self.regs[base + dst_done as usize] = JsValue::from_bool(done);
                    None
                })
            }
            Instr::IterClose { iter } => {
                let it = self.regs[base + iter as usize];
                heap.iterator_close(self, it).map(|()| None)
            }
            Instr::Yield { dst, val } => {
                let yielded = self.regs[base + val as usize];
                let (finished, rare) = self.pop_frame_with_rare();
                let saved_regs = self.regs[finished.base as usize..self.regs_top].to_vec();
                self.regs_top = finished.base as usize;
                if let Some(rare) = rare
                    && let Some(gen_obj) = rare.active_gen
                    && let Some(ExoticObject::Generator(g)) = heap.get_object_exotic_mut(gen_obj)
                {
                    g.regs = saved_regs;
                    g.pc = finished.pc as usize;
                    g.local_cells = rare.local_cells;
                    g.arguments_obj = rare.arguments_obj;
                    g.yield_dst = dst;
                    g.status = GeneratorStatus::SuspendedYield;
                }
                Ok(Some(FrameOutcome::Yielded(yielded)))
            }
            Instr::Await { dst, val } => self.exec_await(heap, frame_idx, base, dst, val),
            Instr::NewRegExpUtf16 {
                dst,
                pattern,
                flags,
            } => {
                let pat = self.prepared.consts[pattern as usize]
                    .as_str_id()
                    .ok_or_else(|| JsError::syntax_error("Invalid RegExp pattern constant"))?;
                let flg = &self.prepared.module.strings[flags as usize];
                let oid = heap.alloc_regexp_string(pat, flg)?;
                self.regs[base + dst as usize] = JsValue::from_obj_id(oid);
                Ok(None)
            }
            Instr::NewRegExp {
                dst,
                pattern,
                flags,
            } => {
                let pat = self.prepared.module.strings[pattern as usize].clone();
                let flg = self.prepared.module.strings[flags as usize].clone();
                heap.alloc_regexp(&pat, &flg).map(|oid| {
                    self.regs[base + dst as usize] = JsValue::from_obj_id(oid);
                    None
                })
            }
            Instr::ImportModule {
                dst,
                spec,
                is_defer,
                ..
            } => {
                // Use the namespace selected during linking, even if the host
                // or filesystem would resolve the same name differently now.
                let spec = &self.prepared.module.strings[spec as usize];
                let Some(ModuleEvalState::Linked { imports }) = self
                    .current_module_key()
                    .and_then(|key| self.module_states.get(key))
                else {
                    return Err(JsError::error("Static import outside module linking"));
                };
                let ns = *imports
                    .get(spec)
                    .ok_or_else(|| JsError::error(format!("Unlinked import '{spec}'")))?;
                let ns = if is_defer {
                    let key = self.module_key_by_ns.get(&ns).cloned();
                    key.and_then(|key| self.deferred_namespace(heap, &key))
                        .unwrap_or(ns)
                } else {
                    ns
                };
                self.regs[base + dst as usize] = JsValue::from_obj_id(ns);
                Ok(None)
            }
            Instr::DynamicImport { dst, spec, opts }
            | Instr::DynamicImportDefer { dst, spec, opts } => {
                let is_defer = matches!(instr, Instr::DynamicImportDefer { .. });
                let spec_val = self.regs[base + spec as usize];
                let spec_res = heap
                    .to_string_checked(self, spec_val)
                    .map(|spec_sid| heap.get_str(spec_sid).to_owned());
                // ECMA-262 EvaluateImportCall validates the options after the specifier, and
                // rejects the returned promise on any abrupt completion.
                let spec_res = spec_res.and_then(|specifier| {
                    let opts_val = if opts != u16::MAX {
                        self.regs[base + opts as usize]
                    } else {
                        JsValue::UNDEFINED
                    };
                    let is_json = self.import_options_is_json(heap, opts_val)?;
                    Ok((specifier, is_json))
                });
                let pid = heap.alloc_promise();
                self.regs[base + dst as usize] = JsValue::from_obj_id(pid);
                // The host loads the module later, relative to the module that called `import()`.
                match spec_res {
                    Ok((specifier, is_json)) => heap.enqueue_dynamic_import(DynamicImport {
                        promise: pid,
                        specifier,
                        referrer: self.current_module_key().map(str::to_owned),
                        is_json,
                        is_defer,
                    }),
                    Err(err) => {
                        let reason = error_to_js_value(heap, err);
                        heap.reject_promise(pid, reason);
                    }
                }
                Ok(None)
            }
            Instr::DynamicImportSource { dst, spec, .. } => {
                let spec_val = self.regs[base + spec as usize];
                let spec_res = heap
                    .to_string_checked(self, spec_val)
                    .map(|spec_sid| heap.get_str(spec_sid).to_owned());
                let pid = heap.alloc_promise();
                self.regs[base + dst as usize] = JsValue::from_obj_id(pid);
                let err = match spec_res {
                    Ok(spec_str) => self.load_module_source(&spec_str),
                    Err(e) => e,
                };
                let ev = error_to_js_value(heap, err);
                heap.reject_promise(pid, ev);
                Ok(None)
            }
            Instr::LoadImportMeta { dst } => {
                let key = self
                    .current_module_key()
                    .map(str::to_owned)
                    .unwrap_or_else(|| "<module>".to_owned());
                let meta_oid = if let Some(&oid) = self.module_meta.get(&key) {
                    oid
                } else {
                    let oid = heap.alloc_object_with_proto(None);
                    let url_key = heap.intern("url");
                    let url_str = self.module_loader.import_meta_url(&key);
                    let url_val = JsValue::from_str_id(heap.alloc_string(url_str));
                    heap.set_object_prop(oid, url_key, url_val);
                    self.module_meta.insert(key, oid);
                    oid
                };
                self.regs[base + dst as usize] = JsValue::from_obj_id(meta_oid);
                Ok(None)
            }
            Instr::ExportBinding { name, val } => {
                let key = self.prepared.str_ids[name as usize];
                let v = self.regs[base + val as usize];
                if let Some(ns) = self.frame_module_exports(frame_idx) {
                    heap.set_module_binding(ns, key, v);
                }
                Ok(None)
            }
            // Module linking resolves re-exported names, so the compiler no longer emits these
            // instructions. They have no effect in previously serialized code.
            Instr::ReexportBinding { .. } | Instr::ExportStar { .. } => Ok(None),
            _ => unreachable!("unexpected instruction routed to exec_cold_instr: {instr:?}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_call_from_regs(
        &mut self,
        heap: &mut Heap,
        callee_val: JsValue,
        this_val: JsValue,
        args_start: usize,
        argc: usize,
        dst_idx: usize,
        construct_obj: Option<ObjId>,
    ) -> JsResult<()> {
        if let Some(fid) = callee_val.as_func_id() {
            let (proto_id, effective_this, module_exports) = {
                let cl = heap.get_closure(fid);
                if cl.is_class_constructor {
                    cold_path();
                    return Err(class_constructor_call_error(heap, fid));
                }
                (
                    cl.proto_id,
                    cl.bound_this.unwrap_or(this_val),
                    cl.module_exports,
                )
            };
            return self.push_or_call_closure_from_regs(
                heap,
                fid,
                proto_id,
                effective_this,
                module_exports,
                args_start,
                argc,
                dst_idx,
                construct_obj,
            );
        }
        if let Some(nid) = callee_val.as_native_fn_id() {
            let func = heap.native_fn(nid).func;
            let res = self.call_native_from_regs(heap, func, this_val, args_start, argc)?;
            self.regs[dst_idx] = res;
            return Ok(());
        }
        if let Some(oid) = callee_val.as_obj_id() {
            match heap.get_object(oid).exotic() {
                Some(ExoticObject::PromiseResolver { .. }) => {
                    let args: SmallVec<[JsValue; 8]> = self.regs[args_start..args_start + argc]
                        .iter()
                        .copied()
                        .collect();
                    let res = invoke_promise_resolver(heap, self, oid, &args)?;
                    self.regs[dst_idx] = res;
                    return Ok(());
                }
                Some(ExoticObject::BoundNative { func, state, .. }) => {
                    let (func, state) = (*func, *state);
                    let state_val = JsValue::from_obj_id(state);
                    let root_mark = heap.push_gc_root(state_val);
                    let res = self.call_native_from_regs(heap, func, state_val, args_start, argc);
                    heap.truncate_gc_roots(root_mark);
                    self.regs[dst_idx] = res?;
                    return Ok(());
                }
                Some(ExoticObject::BoundFunction(bf)) => {
                    let target = bf.target;
                    let bound_this = bf.bound_this;
                    let mut final_args: SmallVec<[JsValue; 8]> =
                        SmallVec::with_capacity(bf.bound_args.len() + argc);
                    final_args.extend_from_slice(&bf.bound_args);
                    final_args.extend_from_slice(&self.regs[args_start..args_start + argc]);
                    let res = self.invoke(heap, target, bound_this, &final_args)?;
                    self.regs[dst_idx] = res;
                    return Ok(());
                }
                Some(ExoticObject::Proxy(_)) => {
                    let args: SmallVec<[JsValue; 8]> = self.regs[args_start..args_start + argc]
                        .iter()
                        .copied()
                        .collect();
                    let res = heap.proxy_apply(self, oid, this_val, &args)?;
                    self.regs[dst_idx] = res;
                    return Ok(());
                }
                _ => {}
            }
            if let Some(slots) = heap.native_call_slots(oid) {
                let nid = slots.call;
                let func = heap.native_fn(nid).func;
                let res = self.call_native_from_regs(heap, func, this_val, args_start, argc)?;
                self.regs[dst_idx] = res;
                return Ok(());
            }
        }
        Err(JsError::type_error(format!(
            "{} is not a function",
            heap.value_to_string(callee_val)
        )))
    }

    #[inline(always)]
    fn call_native_from_regs(
        &mut self,
        heap: &mut Heap,
        func: NativeFn,
        this_val: JsValue,
        args_start: usize,
        argc: usize,
    ) -> JsResult<JsValue> {
        match argc {
            0 => func(heap, self, this_val, &[]),
            1 => {
                let args = [self.regs[args_start]];
                func(heap, self, this_val, &args)
            }
            2 => {
                let args = [self.regs[args_start], self.regs[args_start + 1]];
                func(heap, self, this_val, &args)
            }
            _ => {
                let args: SmallVec<[JsValue; 8]> =
                    SmallVec::from_slice(&self.regs[args_start..args_start + argc]);
                func(heap, self, this_val, &args)
            }
        }
    }

    fn handle_exception(&mut self, heap: &mut Heap, err: &JsError, min_depth: usize) -> bool {
        if heap.termination_reason().is_some() {
            return false;
        }
        let thrown = match err {
            JsError::Thrown(v) => *v,
            JsError::Runtime { kind, message } => heap.runtime_error_value(kind, message.clone()),
        };

        while self.frames.len() > min_depth {
            let idx = self.frames.len() - 1;
            let proto_id = self.frames[idx].proto_id as usize;
            let fault_pc = self.frames[idx].pc.saturating_sub(1);
            let handlers = &self.prepared.module.functions[proto_id].handlers;
            if let Some(handler) = handlers
                .iter()
                .find(|h| fault_pc >= h.try_start && fault_pc < h.try_end)
            {
                let base = self.frames[idx].base as usize;
                self.regs[base + handler.catch_reg as usize] = thrown;
                self.frames[idx].pc = handler.catch_pc;
                return true;
            }
            self.pop_frame();
        }
        false
    }

    /// Collects unreachable heap objects using all active VM and native roots.
    pub fn maybe_gc(&mut self, heap: &mut Heap) {
        let mut roots = Vec::with_capacity(
            self.regs_top
                + self.frames.len() * 4
                + self.module_cache.len()
                + self.deferred_namespaces.len()
                + self.module_meta.len()
                + self.module_states.len(),
        );
        roots.extend_from_slice(&self.regs[..self.regs_top]);
        roots.extend_from_slice(&self.prepared.consts);
        for &v in &self.prepared.template_cache {
            if v != JsValue::EMPTY {
                roots.push(v);
            }
        }
        for state in self.module_states.values() {
            match state {
                ModuleEvalState::Instantiated { eval_fn, .. }
                | ModuleEvalState::Evaluating { eval_fn }
                | ModuleEvalState::EvaluatingAsync { eval_fn } => roots.push(*eval_fn),
                ModuleEvalState::Failed(JsError::Thrown(val)) => roots.push(*val),
                ModuleEvalState::Linked { .. }
                | ModuleEvalState::Evaluated
                | ModuleEvalState::Failed(JsError::Runtime { .. }) => {}
            }
        }
        for &oid in self.module_cache.values() {
            roots.push(JsValue::from_obj_id(oid));
        }
        for wait in &self.import_waits {
            roots.push(JsValue::from_obj_id(wait.promise));
            roots.push(JsValue::from_obj_id(wait.namespace));
        }
        for &oid in self.deferred_namespaces.values() {
            roots.push(JsValue::from_obj_id(oid));
        }
        for &oid in self.module_meta.values() {
            roots.push(JsValue::from_obj_id(oid));
        }
        let mut root_upvalues = Vec::new();
        for f in &self.frames {
            roots.push(f.this_val);
            if f.closure_id != NONE_U32 {
                roots.push(JsValue::from_func_id(FuncId(f.closure_id)));
            }
            if f.construct_obj != NONE_U32 {
                roots.push(JsValue::from_obj_id(ObjId(f.construct_obj)));
            }
        }
        for rare in &self.rare_frames {
            roots.push(rare.new_target);
            roots.push(rare.construct_val);
            if let Some(arg_oid) = rare.arguments_obj {
                roots.push(JsValue::from_obj_id(arg_oid));
            }
            if let Some(gen_oid) = rare.active_gen {
                roots.push(JsValue::from_obj_id(gen_oid));
            }
            if let Some(ns_oid) = rare.module_exports {
                roots.push(JsValue::from_obj_id(ns_oid));
            }
            root_upvalues.extend_from_slice(&rare.local_cells);
        }
        for &oid in &self.temp_roots {
            roots.push(JsValue::from_obj_id(oid));
        }
        // Native code that runs a nested interpreter loop can hold a computed property key
        // in a Rust local, which the collector does not see.
        heap.set_weak_intern_sweep(self.native_depth + self.native_hosts <= 1);
        heap.collect_garbage_with_upvalues(&roots, &root_upvalues);
        self.release_unused_eval_code(heap);
        // Scrub unused register slots above `regs_top` after sweeping so
        // functions with `needs_reg_init == false` never inherit freed heap
        // handles into a subsequent GC cycle.
        self.scrub_unused_regs();
        self.last_gc_collections = heap.gc_collections;
    }

    fn eval_super_call(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        base: usize,
        args_start: u16,
        argc: u16,
    ) -> JsResult<JsValue> {
        let Some(fid) = self.frames[frame_idx].closure_id() else {
            return Err(JsError::reference_error("super() outside constructor"));
        };
        let field_init = heap.get_closure(fid).field_init;
        // ECMA-262 GetSuperConstructor: the `[[Prototype]]` of the active function.
        let sc = heap.ordinary_prototype_of(JsValue::from_func_id(fid));
        if !heap.is_constructor_val(sc) {
            return Err(JsError::type_error(
                "Super constructor is not a constructor",
            ));
        }
        let args: Vec<JsValue> = if argc == u16::MAX {
            match self.regs[base + args_start as usize].as_arr_id() {
                Some(aid) => heap.get_array(aid).elements.clone(),
                None => Vec::new(),
            }
        } else {
            self.regs[base + args_start as usize..base + args_start as usize + argc as usize]
                .to_vec()
        };
        let cur_new_target = self.frame_new_target(frame_idx);
        let effective_new_target = if cur_new_target.is_undefined() {
            JsValue::from_func_id(fid)
        } else {
            cur_new_target
        };
        let root_mark = heap.temp_roots_mark();
        for &arg in &args {
            heap.push_temp_root(arg);
        }
        let res_val = self.construct_value_with_new_target(heap, sc, &args, effective_new_target);
        heap.truncate_temp_roots(root_mark);
        let res_val = res_val?;
        // ECMA-262 BindThisValue: `this` must not be bound yet.
        if !self.frames[frame_idx].this_val.is_empty() {
            return Err(super_called_twice());
        }
        self.frames[frame_idx].this_val = res_val;
        self.ensure_top_frame_rare(frame_idx).construct_val = res_val;
        if let Some(fi) = field_init {
            self.invoke(heap, fi, res_val, &[])?;
        }
        Ok(res_val)
    }

    /// Runs `super(...)` in an arrow function nested in the derived class constructor `func`,
    /// whose call has the `new.target` value `new_target` (`Instr::SuperCallFrom`).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_super_call_from(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        func: JsValue,
        new_target: JsValue,
        base: usize,
        args_start: u16,
        argc: u16,
    ) -> JsResult<JsValue> {
        let Some(fid) = func.as_func_id() else {
            return Err(JsError::reference_error("super() outside constructor"));
        };
        // The `this` binding of the constructor call: local cell 0 of the constructor, which
        // its arrow functions capture as upvalue 0 (see `Instr::SuperCallFrom`).
        let this_cell = match self.frames[frame_idx].closure_id() {
            Some(cur) if heap.get_closure(cur).is_arrow => {
                heap.get_closure(cur).upvalues.first().copied()
            }
            _ => self
                .frame_rare(frame_idx)
                .and_then(|r| r.local_cells.first().copied()),
        };
        let Some(this_cell) = this_cell else {
            return Err(JsError::reference_error("super() outside constructor"));
        };
        let res_val = self.construct_super(heap, fid, new_target, base, args_start, argc)?;
        // ECMA-262 BindThisValue: `this` must not be bound yet.
        if !heap.get_upvalue(this_cell).is_empty() {
            return Err(super_called_twice());
        }
        heap.set_upvalue(this_cell, res_val);
        // When the constructor call is still running, bind `this` in its frame too, so that
        // the constructor reads it and returns it. Its local cell 0 identifies the call.
        let ctor_frame = (0..self.frames.len()).rev().find(|&idx| {
            self.frame_rare(idx)
                .is_some_and(|r| r.local_cells.first() == Some(&this_cell))
        });
        if let Some(ctor_frame) = ctor_frame {
            self.frames[ctor_frame].this_val = res_val;
            let rare_idx = self.frames[ctor_frame].rare_idx;
            self.rare_frames[rare_idx as usize].construct_val = res_val;
        }
        self.run_field_init(heap, fid, res_val)?;
        Ok(res_val)
    }

    /// Constructs the superclass of the derived class constructor `fid` with `new_target`
    /// and the arguments of a `SuperCall` instruction (ECMA-262 SuperCall steps 3-6).
    fn construct_super(
        &mut self,
        heap: &mut Heap,
        fid: FuncId,
        new_target: JsValue,
        base: usize,
        args_start: u16,
        argc: u16,
    ) -> JsResult<JsValue> {
        // ECMA-262 GetSuperConstructor: the `[[Prototype]]` of the active function.
        let sc = heap.ordinary_prototype_of(JsValue::from_func_id(fid));
        if !heap.is_constructor_val(sc) {
            return Err(JsError::type_error(
                "Super constructor is not a constructor",
            ));
        }
        let args: Vec<JsValue> = if argc == u16::MAX {
            match self.regs[base + args_start as usize].as_arr_id() {
                Some(aid) => heap.get_array(aid).elements.clone(),
                None => Vec::new(),
            }
        } else {
            self.regs[base + args_start as usize..base + args_start as usize + argc as usize]
                .to_vec()
        };
        let root_mark = heap.temp_roots_mark();
        for &arg in &args {
            heap.push_temp_root(arg);
        }
        let res_val = self.construct_value_with_new_target(heap, sc, &args, new_target);
        heap.truncate_temp_roots(root_mark);
        res_val
    }

    /// Runs the field initializer of the class constructor `fid` on `this_val`
    /// (ECMA-262 InitializeInstanceElements).
    fn run_field_init(&mut self, heap: &mut Heap, fid: FuncId, this_val: JsValue) -> JsResult<()> {
        if let Some(fi) = heap.get_closure(fid).field_init {
            let root_mark = heap.temp_roots_mark();
            heap.push_temp_root(this_val);
            let res = self.invoke(heap, fi, this_val, &[]);
            heap.truncate_temp_roots(root_mark);
            res?;
        }
        Ok(())
    }

    /// Returns the `this` value of the frame `frame_idx` for a super property reference
    /// (ECMA-262 GetThisBinding), which throws in a derived constructor before `super()`.
    ///
    /// An arrow function created in a derived constructor before `super()` captured an
    /// uninitialized `this`. Its upvalue 0 is the `this` binding of the constructor, which
    /// `super()` initialized since then (see `Instr::SuperCallFrom`).
    fn super_receiver(&self, heap: &Heap, frame_idx: usize) -> JsResult<JsValue> {
        let receiver = self.frames[frame_idx].this_val;
        if !receiver.is_empty() {
            return Ok(receiver);
        }
        let lexical = self.frames[frame_idx]
            .closure_id()
            .map(|fid| heap.get_closure(fid))
            .filter(|cl| cl.is_arrow)
            .and_then(|cl| cl.upvalues.first())
            .map(|&uv| heap.get_upvalue(uv))
            .filter(|v| !v.is_empty());
        lexical.ok_or_else(this_before_super)
    }

    /// Returns the base of a super property reference in the running function (ECMA-262
    /// `GetSuperBase`), or `None` when the function has no [[HomeObject]].
    fn super_base(&self, heap: &Heap, frame_idx: usize) -> JsResult<Option<JsValue>> {
        let Some(fid) = self.frames[frame_idx].closure_id() else {
            return Err(JsError::reference_error("super property outside method"));
        };
        Ok(match heap.get_closure(fid).home_object {
            Some(h) if h.is_object() || h.is_function() => Some(heap.ordinary_prototype_of(h)),
            _ => None,
        })
    }

    /// Reads the super property with the unconverted property name `key`.
    fn eval_super_get(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        key: JsValue,
    ) -> JsResult<JsValue> {
        let receiver = self.super_receiver(heap, frame_idx)?;
        // ECMA-262 MakeSuperPropertyReference gets the base before GetValue converts the key.
        let Some(super_target) = self.super_base(heap, frame_idx)? else {
            return Ok(JsValue::UNDEFINED);
        };
        // ECMA-262 GetValue: ToObject(base) throws for a `null` base.
        if super_target.is_null() {
            return Err(JsError::type_error(
                "Cannot read properties of null (reading a super property)",
            ));
        }
        // The key conversion can run user code that replaces the prototype and collects
        // garbage, so root the base until the read completes.
        let root_mark = heap.temp_roots_mark();
        heap.push_temp_root(super_target);
        let res = heap.to_prop_key_invoker(self, key).and_then(|pkey| {
            heap.get_prop_key_with_receiver_invoker(self, super_target, pkey, receiver)
        });
        heap.truncate_temp_roots(root_mark);
        res
    }

    /// Performs `GetValue` (`set` is `None`) or `PutValue` (`set` is the value and the
    /// strictness of the code) of a super property reference with the base `base` and the
    /// unconverted property name `key`.
    fn eval_super_ref(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        base: JsValue,
        key: JsValue,
        set: Option<(JsValue, bool)>,
    ) -> JsResult<JsValue> {
        // ECMA-262 GetValue and PutValue: ToObject(base), then ToPropertyKey(name).
        if base.is_nullish() {
            return Err(JsError::type_error(format!(
                "Cannot {} properties of {} (a super property)",
                if set.is_some() { "set" } else { "read" },
                if base.is_null() { "null" } else { "undefined" },
            )));
        }
        let pkey = heap.to_prop_key_invoker(self, key)?;
        let receiver = self.super_receiver(heap, frame_idx)?;
        let Some((val, strict)) = set else {
            return heap.get_prop_key_with_receiver_invoker(self, base, pkey, receiver);
        };
        let root_mark = heap.temp_roots_mark();
        if let PropKey::Str(s) = pkey {
            heap.push_temp_root(JsValue::from_str_id(s));
        }
        let res = heap.ordinary_set(self, base, pkey, val, receiver);
        heap.truncate_temp_roots(root_mark);
        if !res? && strict {
            return Err(JsError::type_error(
                "Cannot assign to a read-only super property",
            ));
        }
        Ok(val)
    }
}

/// Allocates the arguments object of a call of the function `proto` with the function
/// object `callee`, the argument values `args`, and the local cells `local_cells`.
fn alloc_arguments_obj(
    heap: &mut Heap,
    proto: &FunctionProto,
    callee: JsValue,
    args: &[JsValue],
    local_cells: &[UpvalueId],
) -> ObjId {
    if !proto.mapped_arguments {
        return heap.alloc_arguments_object(args, ArgumentsCallee::Thrower, &[]);
    }
    // Each parameter for which an argument is passed is mapped to its local cell. The
    // compiler puts the parameters of a function that references `arguments` in cells.
    let mapped_len = args.len().min(proto.arity as usize);
    let mapped: SmallVec<[(usize, UpvalueId); 8]> = proto
        .captured_params
        .iter()
        .filter(|&&(reg, _)| (reg as usize) < mapped_len)
        .filter_map(|&(reg, slot)| Some((reg as usize, *local_cells.get(slot as usize)?)))
        .collect();
    heap.alloc_arguments_object(args, ArgumentsCallee::Function(callee), &mapped)
}

fn rebase_instr(instr: &mut Instr, str_off: u32, const_off: u32, fn_off: u32, site_off: u32) {
    match instr {
        Instr::LoadConst { idx, .. } => *idx += const_off,
        Instr::GetTemplateObject { site_id, .. } => *site_id += site_off,
        Instr::GetGlobal { name, .. }
        | Instr::GetGlobalOrUndef { name, .. }
        | Instr::SetGlobal { name, .. }
        | Instr::InitGlobal { name, .. }
        | Instr::DeleteGlobal { name, .. }
        | Instr::GetWithBinding { name, .. }
        | Instr::SetWithBinding { name, .. }
        | Instr::ResolveWith { name, .. } => *name += str_off,
        Instr::GetProp { key, .. }
        | Instr::SetProp { key, .. }
        | Instr::DefineOwnProp { key, .. }
        | Instr::CallMethod { key, .. }
        | Instr::GetSuperProp { key, .. } => *key += str_off,
        Instr::ThrowTypeError { msg }
        | Instr::ThrowReferenceError { msg }
        | Instr::CheckTdz { name: msg, .. } => *msg += str_off,
        Instr::DeclareGlobals { decls } => *decls += str_off,
        Instr::DirectEval { ctx, .. } => *ctx += str_off,
        Instr::MakeClosure { proto_id, .. } | Instr::CallKnown { proto_id, .. } => {
            *proto_id += fn_off;
        }
        Instr::NewRegExpUtf16 { pattern, flags, .. } => {
            *pattern += const_off;
            *flags += str_off;
        }
        Instr::NewRegExp { pattern, flags, .. } => {
            *pattern += str_off;
            *flags += str_off;
        }
        Instr::ImportModule { spec, .. } => *spec += str_off,
        Instr::ExportBinding { name, .. } => *name += str_off,
        Instr::ReexportBinding { name, src_name, .. } => {
            *name += str_off;
            *src_name += str_off;
        }
        _ => {}
    }
}

impl Vm {
    /// Calls `callee` with `args` from an `Instr::DirectEval` call site whose static context
    /// is the module string `ctx` and whose `this` value is `this_val`: a direct eval when
    /// `callee` is `%eval%`, and a plain call otherwise.
    pub fn call_direct_eval(
        &mut self,
        heap: &mut Heap,
        callee: JsValue,
        args: &[JsValue],
        ctx: u32,
        this_val: JsValue,
    ) -> JsResult<JsValue> {
        let ctx = self.direct_eval_context(heap, ctx);
        // The first argument is the environment closure of the call site.
        let (env, args) = match args.split_first() {
            Some((&env, rest)) if !ctx.bindings.is_empty() => (Some(env), rest),
            _ => (None, args),
        };
        if !heap.is_intrinsic_eval(callee) {
            return self.invoke(heap, callee, JsValue::UNDEFINED, args);
        }
        let arg = args.first().copied().unwrap_or(JsValue::UNDEFINED);
        self.perform_direct_eval(heap, arg, &ctx, env, this_val)
    }

    /// Decodes the static context of the `Instr::DirectEval` call site in the module string
    /// `ctx`. When it has bindings, the first argument of the call is the environment closure.
    pub fn direct_eval_context(&self, heap: &Heap, ctx: u32) -> DirectEvalContext {
        DirectEvalContext::decode(heap.get_str(self.prepared.str_ids[ctx as usize]))
    }

    /// ECMA-262 PerformEval with `direct = true` for the argument `arg` of a call site with
    /// the static context `ctx`. The eval code gets the `this` value `this_val` of the call
    /// site, and the bindings of the call site from the environment closure `env`.
    fn perform_direct_eval(
        &mut self,
        heap: &mut Heap,
        arg: JsValue,
        ctx: &DirectEvalContext,
        env: Option<JsValue>,
        this_val: JsValue,
    ) -> JsResult<JsValue> {
        let Some(sid) = arg.as_str_id() else {
            return Ok(arg);
        };
        let env = env.and_then(JsValue::as_func_id);
        self.eval_string(heap, sid, ctx, env, this_val)
    }

    /// Compiles and runs the eval code `sid`. Its main function is a closure with the
    /// upvalues of the environment closure `env`.
    fn eval_string(
        &mut self,
        heap: &mut Heap,
        sid: StrId,
        ctx: &DirectEvalContext,
        env: Option<FuncId>,
        this_val: JsValue,
    ) -> JsResult<JsValue> {
        heap.check_execution()?;
        let module = match heap.unpaired_units(sid) {
            Some(units) => sje_compiler::compile_eval_utf16(units, "<eval>", ctx),
            None => compile_direct_eval_source(heap.get_str(sid), "<eval>", ctx),
        }
        .map_err(|e| JsError::syntax_error(e.message))?;
        let entry_proto = self.append_eval_module(module, heap);
        let closure = env.map(|env| {
            let mut closure = heap.get_closure(env).clone();
            closure.proto_id = entry_proto;
            closure.is_arrow = false;
            closure.bound_this = None;
            heap.alloc_closure(closure)
        });
        self.call_proto(heap, entry_proto, closure, this_val, &[], None)
    }
}

impl JsInvoker for Vm {
    fn closure_is_strict(&self, heap: &Heap, fid: FuncId) -> Option<bool> {
        let proto_id = heap.get_closure(fid).proto_id as usize;
        Some(self.prepared.module.functions[proto_id].strict)
    }

    fn closure_source_text(&self, heap: &Heap, fid: FuncId) -> Option<String> {
        let module = &self.prepared.module;
        let range = module
            .functions
            .get(heap.get_closure(fid).proto_id as usize)?
            .source;
        if range.is_empty() {
            return None;
        }
        module
            .source
            .get(range.start as usize..range.end as usize)
            .map(str::to_owned)
    }

    fn eval_source(&mut self, heap: &mut Heap, source: &str) -> JsResult<JsValue> {
        heap.check_execution()?;
        let module =
            compile_source(source, "<eval>").map_err(|e| JsError::syntax_error(e.message))?;
        let entry_proto = self.append_eval_module(module, heap);
        let global_this = JsValue::from_obj_id(heap.global_obj);
        self.call_proto(heap, entry_proto, None, global_this, &[], None)
    }

    fn evaluate_module_sync(&mut self, heap: &mut Heap, ns: ObjId) -> JsResult<()> {
        self.evaluate_module_sync_by_ns(heap, ns)
    }

    fn indirect_eval_string(&mut self, heap: &mut Heap, sid: StrId) -> JsResult<JsValue> {
        let global_this = JsValue::from_obj_id(heap.global_obj);
        self.eval_string(heap, sid, &DirectEvalContext::default(), None, global_this)
    }

    fn indirect_eval(&mut self, heap: &mut Heap, source: &str) -> JsResult<JsValue> {
        heap.check_execution()?;
        let module = compile_direct_eval_source(source, "<eval>", &DirectEvalContext::default())
            .map_err(|e| JsError::syntax_error(e.message))?;
        let entry_proto = self.append_eval_module(module, heap);
        let global_this = JsValue::from_obj_id(heap.global_obj);
        self.call_proto(heap, entry_proto, None, global_this, &[], None)
    }

    fn resume_generator(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        val: JsValue,
        kind: GeneratorResumeKind,
    ) -> JsResult<JsValue> {
        heap.check_execution()?;
        let status = match heap.get_object(gen_obj).exotic() {
            Some(ExoticObject::Generator(g)) if !g.is_async => g.status,
            _ => return Err(JsError::type_error("Incompatible generator receiver")),
        };
        match status {
            GeneratorStatus::Executing | GeneratorStatus::SuspendedAwait => {
                return Err(JsError::type_error("Generator is already running"));
            }
            GeneratorStatus::Completed => {
                return match kind {
                    GeneratorResumeKind::Next => {
                        Ok(make_iter_result(heap, JsValue::UNDEFINED, true))
                    }
                    GeneratorResumeKind::Return => Ok(make_iter_result(heap, val, true)),
                    GeneratorResumeKind::Throw => Err(JsError::Thrown(val)),
                };
            }
            GeneratorStatus::SuspendedStart => match kind {
                GeneratorResumeKind::Return => {
                    Self::mark_gen_completed(heap, gen_obj);
                    return Ok(make_iter_result(heap, val, true));
                }
                GeneratorResumeKind::Throw => {
                    Self::mark_gen_completed(heap, gen_obj);
                    return Err(JsError::Thrown(val));
                }
                GeneratorResumeKind::Next => {}
            },
            GeneratorStatus::SuspendedYield => {}
        }

        let entry_depth = self.frames.len();
        let outcome = if kind == GeneratorResumeKind::Return {
            if let Some((handler_pc, ret_reg)) = self.find_return_handler(heap, gen_obj) {
                self.push_suspended_gen_return_frame(heap, gen_obj, val, handler_pc, ret_reg)?;
                self.run_loop_outcome(heap, entry_depth)
            } else {
                Self::mark_gen_completed(heap, gen_obj);
                return Ok(make_iter_result(heap, val, true));
            }
        } else {
            let resume_arg = match kind {
                GeneratorResumeKind::Next => Some((val, false)),
                GeneratorResumeKind::Throw => Some((val, true)),
                GeneratorResumeKind::Return => None,
            };
            let injected = self.push_suspended_gen_frame(heap, gen_obj, resume_arg)?;
            if let Some(err) = injected {
                if self.handle_exception(heap, &err, entry_depth) {
                    self.run_loop_outcome(heap, entry_depth)
                } else {
                    self.unwind_frames_to(entry_depth);
                    Err(err)
                }
            } else {
                self.run_loop_outcome(heap, entry_depth)
            }
        };
        match outcome {
            Ok(FrameOutcome::Yielded(v)) => Ok(make_iter_result(heap, v, false)),
            Ok(FrameOutcome::Returned(v)) => {
                Self::mark_gen_completed(heap, gen_obj);
                Ok(make_iter_result(heap, v, true))
            }
            Ok(FrameOutcome::Awaited(v)) => Ok(make_iter_result(heap, v, false)),
            Err(e) => {
                self.unwind_frames_to(entry_depth);
                Self::mark_gen_completed(heap, gen_obj);
                Err(e)
            }
        }
    }

    fn resume_async(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        is_throw: bool,
    ) -> JsResult<()> {
        heap.check_execution()?;
        let (is_gen, status) = match heap.get_object(gen_obj).exotic() {
            Some(ExoticObject::Generator(g)) => (g.is_generator, g.status),
            _ => return Ok(()),
        };
        if is_gen {
            if status != GeneratorStatus::SuspendedAwait {
                return Ok(());
            }
            self.step_async_gen(heap, gen_obj, promise_id, val, is_throw)?;
            self.drain_async_gen_queue(heap, gen_obj)
        } else {
            self.drive_async_frame(heap, gen_obj, promise_id, Some((val, is_throw)))
        }
    }

    fn run_dynamic_import(&mut self, heap: &mut Heap, import: DynamicImport) -> JsResult<()> {
        let referrer = import.referrer.as_deref();
        let linked = self.load_and_link_module(heap, &import.specifier, referrer, import.is_json);
        let (key, ns) = match linked {
            Ok(linked) => linked,
            Err(err) => {
                // A load or link error rejects the promise at once.
                let reason = error_to_js_value(heap, err);
                heap.reject_promise(import.promise, reason);
                return Ok(());
            }
        };
        let outcome = if import.is_defer {
            self.evaluate_deferred(heap, &key)
        } else {
            self.evaluate_module_by_key(heap, &key)
                .map(|()| (ns, vec![key]))
        };
        self.settle_import(heap, import.promise, outcome);
        Ok(())
    }

    fn finish_async_module(
        &mut self,
        heap: &mut Heap,
        namespace: ObjId,
        outcome: Result<JsValue, JsValue>,
    ) -> JsResult<()> {
        let Some(key) = self.module_key_by_ns.get(&namespace).cloned() else {
            return Ok(());
        };
        match outcome {
            Ok(_) => self.async_module_fulfilled(heap, &key),
            Err(reason) => {
                self.async_module_rejected(heap, &key, JsError::Thrown(reason));
                Ok(())
            }
        }
    }

    fn resume_async_generator(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        val: JsValue,
        kind: GeneratorResumeKind,
    ) -> JsResult<JsValue> {
        heap.check_execution()?;
        let step_promise = heap.alloc_promise();
        let should_drain = match heap.get_object_exotic_mut(gen_obj) {
            Some(ExoticObject::Generator(g)) if g.is_async && g.is_generator => {
                g.async_queue.push_back(AsyncGenRequest {
                    kind,
                    val,
                    promise_id: step_promise,
                });
                g.async_queue.len() == 1
                    && !matches!(
                        g.status,
                        GeneratorStatus::Executing | GeneratorStatus::SuspendedAwait
                    )
            }
            _ => {
                let ev = error_to_js_value(
                    heap,
                    JsError::type_error("Incompatible async generator receiver"),
                );
                heap.reject_promise(step_promise, ev);
                return Ok(JsValue::from_obj_id(step_promise));
            }
        };
        if should_drain {
            let root_len = self.temp_roots.len();
            self.temp_roots.push(gen_obj);
            self.temp_roots.push(step_promise);
            let res = self.drain_async_gen_queue(heap, gen_obj);
            self.temp_roots.truncate(root_len);
            res?;
        }
        Ok(JsValue::from_obj_id(step_promise))
    }

    fn finish_async_gen_return(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        is_rejected: bool,
    ) -> JsResult<()> {
        heap.check_execution()?;
        let resume = match heap.get_object_exotic_mut(gen_obj) {
            Some(ExoticObject::Generator(g)) => {
                let r = g.awaiting_return_resume;
                g.awaiting_return_resume = false;
                r
            }
            _ => false,
        };
        if resume {
            if is_rejected {
                self.step_async_gen(heap, gen_obj, promise_id, val, true)?;
            } else if let Some((handler_pc, ret_reg)) = self.find_return_handler(heap, gen_obj) {
                self.step_async_gen_return(heap, gen_obj, promise_id, val, handler_pc, ret_reg)?;
            } else {
                Self::pop_async_gen_request(heap, gen_obj);
                Self::mark_gen_completed(heap, gen_obj);
                let r = make_iter_result(heap, val, true);
                heap.fulfill_promise_direct(promise_id, r);
            }
        } else {
            Self::pop_async_gen_request(heap, gen_obj);
            Self::mark_gen_completed(heap, gen_obj);
            if is_rejected {
                heap.reject_promise(promise_id, val);
            } else {
                let r = make_iter_result(heap, val, true);
                heap.fulfill_promise_direct(promise_id, r);
            }
        }
        self.drain_async_gen_queue(heap, gen_obj)
    }

    fn invoke(
        &mut self,
        heap: &mut Heap,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        heap.check_execution()?;
        if let Some(fid) = callee.as_func_id() {
            let cl = heap.get_closure(fid);
            if cl.is_class_constructor {
                cold_path();
                return Err(class_constructor_call_error(heap, fid));
            }
            let proto_id = cl.proto_id;
            let effective_this = cl.bound_this.unwrap_or(this_val);
            return self.call_proto(heap, proto_id, Some(fid), effective_this, args, None);
        }
        // A native function that runs here can hold computed property keys in Rust locals
        // while it calls back into the interpreter, so the collector counts it as nesting.
        if let Some(nid) = callee.as_native_fn_id() {
            let func = heap.native_fn(nid).func;
            self.enter_native_host();
            let res = func(heap, self, this_val, args);
            self.leave_native_host();
            return res;
        }
        if let Some(oid) = callee.as_obj_id() {
            match heap.get_object(oid).exotic() {
                Some(ExoticObject::PromiseResolver { .. }) => {
                    return invoke_promise_resolver(heap, self, oid, args);
                }
                Some(ExoticObject::BoundNative { func, state, .. }) => {
                    let (func, state) = (*func, *state);
                    let root_mark = heap.push_gc_root(JsValue::from_obj_id(state));
                    self.enter_native_host();
                    let res = func(heap, self, JsValue::from_obj_id(state), args);
                    self.leave_native_host();
                    heap.truncate_gc_roots(root_mark);
                    return res;
                }
                Some(ExoticObject::BoundFunction(bf)) => {
                    let target = bf.target;
                    let bound_this = bf.bound_this;
                    let mut final_args: SmallVec<[JsValue; 8]> =
                        SmallVec::with_capacity(bf.bound_args.len() + args.len());
                    final_args.extend_from_slice(&bf.bound_args);
                    final_args.extend_from_slice(args);
                    return self.invoke(heap, target, bound_this, &final_args);
                }
                Some(ExoticObject::Proxy(_)) => {
                    self.enter_native_host();
                    let res = heap.proxy_apply(self, oid, this_val, args);
                    self.leave_native_host();
                    return res;
                }
                _ => {}
            }
            if let Some(slots) = heap.native_call_slots(oid) {
                let nid = slots.call;
                let func = heap.native_fn(nid).func;
                self.enter_native_host();
                let res = func(heap, self, this_val, args);
                self.leave_native_host();
                return res;
            }
        }
        Err(JsError::type_error(format!(
            "{} is not a function",
            heap.value_to_string(callee)
        )))
    }

    fn construct_value_with_new_target(
        &mut self,
        heap: &mut Heap,
        target: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> JsResult<JsValue> {
        heap.check_execution()?;
        if let Some(fid) = target.as_func_id() {
            let (cl_proto, is_constructor, has_super) = {
                let cl = heap.get_closure(fid);
                (cl.proto_id, cl.is_constructor, cl.is_derived)
            };
            if !is_constructor {
                return Err(JsError::type_error("Target is not a constructor"));
            }
            if has_super {
                // The `this` binding of a derived constructor is uninitialized until
                // `super()` binds it (ECMA-262 OrdinaryCallBindThis is not performed).
                return self.call_proto_with_new_target(
                    heap,
                    cl_proto,
                    Some(fid),
                    JsValue::EMPTY,
                    args,
                    None,
                    new_target,
                );
            }
            let proto = if new_target == target {
                heap.closure_instance_prototype(fid)
            } else {
                prototype_from_constructor(self, heap, new_target, heap.protos.object_proto)?
            };
            let inst = heap.alloc_object_with_proto_value(proto);
            let field_init = heap.get_closure(fid).field_init;
            if let Some(fi) = field_init {
                let root_mark = heap.temp_roots_mark();
                heap.push_temp_root(JsValue::from_obj_id(inst));
                let init_res = self.invoke(heap, fi, JsValue::from_obj_id(inst), &[]);
                heap.truncate_temp_roots(root_mark);
                init_res?;
            }
            if new_target == target {
                return self.call_proto(
                    heap,
                    cl_proto,
                    Some(fid),
                    JsValue::from_obj_id(inst),
                    args,
                    Some(inst),
                );
            }
            return self.call_proto_with_new_target(
                heap,
                cl_proto,
                Some(fid),
                JsValue::from_obj_id(inst),
                args,
                Some(inst),
                new_target,
            );
        }
        let mut custom_construct_nid = None;
        if let Some(oid) = target.as_obj_id() {
            match heap.get_object(oid).exotic() {
                Some(ExoticObject::Proxy(_)) => {
                    return heap.proxy_construct(self, oid, args, new_target);
                }
                Some(ExoticObject::BoundFunction(bf)) => {
                    let bound_target = bf.target;
                    let mut final_args: SmallVec<[JsValue; 8]> =
                        SmallVec::with_capacity(bf.bound_args.len() + args.len());
                    final_args.extend_from_slice(&bf.bound_args);
                    final_args.extend_from_slice(args);
                    let next_new_target = if new_target == target {
                        bound_target
                    } else {
                        new_target
                    };
                    if !heap.is_constructor_val(bound_target) {
                        return Err(JsError::type_error("Target is not a constructor"));
                    }
                    return self.construct_value_with_new_target(
                        heap,
                        bound_target,
                        &final_args,
                        next_new_target,
                    );
                }
                Some(
                    ExoticObject::PromiseResolver { .. }
                    | ExoticObject::BoundNative {
                        is_constructor: false,
                        ..
                    },
                ) => {
                    return Err(JsError::type_error("Target is not a constructor"));
                }
                _ => {}
            }
            let slots = heap.native_call_slots(oid);
            if slots.is_some_and(|slots| !slots.is_constructor) {
                return Err(JsError::type_error("Target is not a constructor"));
            }
            if new_target != target
                && (Some(oid) == heap.array_buffer_ctor
                    || Some(oid) == heap.shared_array_buffer_ctor)
            {
                return heap.construct_array_buffer(
                    self,
                    args,
                    Some(new_target),
                    Some(oid) == heap.shared_array_buffer_ctor,
                );
            }
            if new_target != target && Some(oid) == heap.data_view_ctor {
                return heap.construct_data_view(self, args, Some(new_target));
            }
            if Some(oid) == heap.iterator_ctor {
                // `Iterator` is abstract: only a subclass `new.target` can construct it.
                if new_target == target {
                    return Err(JsError::type_error(
                        "Iterator is abstract and cannot be constructed directly",
                    ));
                }
                let proto =
                    prototype_from_constructor(self, heap, new_target, heap.protos.iterator_proto)?;
                return Ok(JsValue::from_obj_id(
                    heap.alloc_object_with_proto_value(proto),
                ));
            }
            if new_target != target && Some(oid) == heap.object_ctor {
                let proto =
                    prototype_from_constructor(self, heap, new_target, heap.protos.object_proto)?;
                return Ok(JsValue::from_obj_id(
                    heap.alloc_object_with_proto_value(proto),
                ));
            }
            custom_construct_nid = slots.and_then(|slots| slots.construct);
        }
        if new_target != target
            && let Some(nid) = custom_construct_nid
            && let Some(kind) = heap.collection_kind(nid)
        {
            // The collection constructors read the adder method through the prototype
            // that `new_target` supplies, so they set it before they consume the iterable.
            return heap.construct_collection(self, kind, args, Some(new_target));
        }
        let inst = if let Some(nid) = custom_construct_nid {
            let func = heap.native_fn(nid).func;
            func(heap, self, JsValue::UNDEFINED, args)?
        } else if let Some(nid) = target.as_native_fn_id()
            && !heap.native_fn(nid).is_constructor
        {
            return Err(not_a_constructor(heap, nid));
        } else {
            self.invoke(heap, target, JsValue::UNDEFINED, args)?
        };
        if new_target != target
            && inst.is_object_like()
            && !inst.as_obj_id().is_some_and(|id| heap.is_proxy_obj(id))
        {
            let root_mark = heap.temp_roots_mark();
            heap.push_temp_root(inst);
            let proto_key = heap.well_known.prototype;
            let proto_res = heap.get_property_invoker(self, new_target, proto_key);
            heap.truncate_temp_roots(root_mark);
            let proto = proto_res?;
            if proto.is_object_like() {
                if let Some(oid) = inst.as_obj_id() {
                    heap.set_object_prototype_value(oid, proto);
                } else if inst.is_array() || inst.is_map() || inst.is_set() || inst.is_callable() {
                    heap.set_prototype_of_val(self, inst, proto)?;
                }
            }
            // `RegExpAlloc` enables the legacy features only when `new.target`
            // is `%RegExp%`.
            if let Some(oid) = inst.as_obj_id() {
                heap.disable_regexp_legacy_features(oid);
            }
        }
        Ok(inst)
    }
}

/// Returns the `[[Prototype]]` for an object that `new_target` constructs: its `prototype`
/// property when that is an Object, else `default` (ECMA-262 GetPrototypeFromConstructor).
fn prototype_from_constructor(
    vm: &mut Vm,
    heap: &mut Heap,
    new_target: JsValue,
    default: ObjId,
) -> JsResult<JsValue> {
    let proto_key = heap.well_known.prototype;
    let proto = heap.get_property_invoker(vm, new_target, proto_key)?;
    Ok(if proto.is_object_like() {
        proto
    } else {
        JsValue::from_obj_id(default)
    })
}

/// Returns the `TypeError` for a call of the class constructor `fid` without `new`.
#[cold]
pub fn class_constructor_call_error(heap: &Heap, fid: FuncId) -> JsError {
    let name = heap.get_str(heap.get_closure(fid).name);
    JsError::type_error(format!(
        "Class constructor {name} cannot be invoked without 'new'"
    ))
}

/// Returns the `TypeError` for `new` on the non-constructor native function `nid`.
#[cold]
fn not_a_constructor(heap: &Heap, nid: NativeFnId) -> JsError {
    let name = heap.get_str(heap.native_fn(nid).name);
    JsError::type_error(format!("{name} is not a constructor"))
}

impl VmIc {
    /// Looks up a cached own-slot or 1-hop prototype-chain data property.
    #[inline(always)]
    pub fn get_prop_fast(&self, heap: &Heap, oid: ObjId) -> Option<JsValue> {
        match *self {
            Self::OwnSlot { shape_id, slot } => {
                let obj = heap.get_object(oid);
                if obj.shape_id == shape_id && obj.is_fast_shape() {
                    Some(obj.get_slot(slot as usize))
                } else {
                    None
                }
            }
            Self::OwnAttrsRead {
                gc_epoch,
                oid: cached_oid,
                shape_id,
                slot,
                attrs_version,
            } => {
                if oid != cached_oid
                    || gc_epoch != heap.gc_collections
                    || attrs_version != heap.proto_set_version
                {
                    return None;
                }
                let obj = heap.get_object(oid);
                if obj.shape_id == shape_id && obj.is_slot_backed() {
                    Some(obj.get_slot(slot as usize))
                } else {
                    None
                }
            }
            Self::ProtoRead { .. } => self.get_proto_prop_fast(heap, oid),
            Self::Uninit | Self::TransitionStore { .. } => None,
        }
    }

    /// Looks up a cached 1-hop prototype-chain data property without walking the chain.
    #[inline(always)]
    pub fn get_proto_prop_fast(&self, heap: &Heap, oid: ObjId) -> Option<JsValue> {
        if let Self::ProtoRead {
            gc_epoch,
            recv_shape,
            proto_oid,
            proto_shape,
            proto_slot,
            attrs_version,
        } = *self
            && gc_epoch == heap.gc_collections
        {
            let obj = heap.get_object(oid);
            if obj.shape_id == recv_shape
                && obj.prototype == JsValue::from_obj_id(proto_oid)
                && obj.is_fast_shape()
            {
                let proto = heap.get_object(proto_oid);
                if proto.shape_id == proto_shape
                    && (proto.is_fast_shape()
                        || (attrs_version == heap.proto_set_version && proto.is_slot_backed()))
                {
                    return Some(proto.get_slot(proto_slot as usize));
                }
            }
        }
        None
    }

    /// Updates a read inline cache entry after a slow-path property lookup.
    #[cold]
    pub fn update_read(&mut self, heap: &Heap, oid: ObjId, key_id: StrId, ic: &ShapeIc) {
        if ic.shape_id != IC_UNINITIALIZED {
            *self = Self::OwnSlot {
                shape_id: ic.shape_id,
                slot: ic.slot,
            };
            return;
        }
        let obj = heap.get_object(oid);
        if !obj.is_fast_shape() {
            if obj.is_slot_backed()
                && !Self::is_accessor_attr(obj, key_id)
                && let Some(slot) = heap.shapes.lookup_slot(obj.shape_id, key_id)
            {
                *self = Self::OwnAttrsRead {
                    gc_epoch: heap.gc_collections,
                    oid,
                    shape_id: obj.shape_id,
                    slot,
                    attrs_version: heap.proto_set_version,
                };
            }
            return;
        }
        if heap.shapes.lookup_slot(obj.shape_id, key_id).is_some() {
            return;
        }
        if let Some(proto_oid) = obj.prototype.as_obj_id() {
            let proto = heap.get_object(proto_oid);
            let attrs_version = if proto.is_fast_shape() {
                Some(0)
            } else if proto.is_slot_backed() && !Self::is_accessor_attr(proto, key_id) {
                Some(heap.proto_set_version)
            } else {
                None
            };
            if let Some(attrs_version) = attrs_version
                && let Some(proto_slot) = heap.shapes.lookup_slot(proto.shape_id, key_id)
            {
                *self = Self::ProtoRead {
                    gc_epoch: heap.gc_collections,
                    recv_shape: obj.shape_id,
                    proto_oid,
                    proto_shape: proto.shape_id,
                    proto_slot,
                    attrs_version,
                };
            }
        }
    }

    /// Returns whether the own property `key_id` of `obj` is an accessor property.
    fn is_accessor_attr(obj: &JsObject, key_id: StrId) -> bool {
        obj.attrs()
            .and_then(|m| m.get(&PropKey::Str(key_id)))
            .is_some_and(|a| matches!(a.kind, PropKind::Accessor { .. }))
    }

    /// Writes a cached own-slot property or applies a cached fast-shape transition store.
    #[inline(always)]
    pub fn set_prop_fast(&self, heap: &mut Heap, oid: ObjId, value: JsValue) -> bool {
        match *self {
            Self::OwnSlot { shape_id, slot } => {
                heap.set_fast_shape_slot(oid, shape_id, slot as usize, value)
            }
            Self::TransitionStore { .. } => self.set_transition_prop_fast(heap, oid, value),
            Self::Uninit | Self::OwnAttrsRead { .. } | Self::ProtoRead { .. } => false,
        }
    }

    /// Applies a cached fast-shape property-addition transition in place,
    /// updating both `JsObject` and `Heap::fast_objects[oid]`.
    #[inline(always)]
    pub fn set_transition_prop_fast(&self, heap: &mut Heap, oid: ObjId, value: JsValue) -> bool {
        if let Self::TransitionStore {
            proto_set_version,
            expected_proto,
            from_shape,
            to_shape,
        } = *self
            && proto_set_version == heap.proto_set_version
        {
            return heap.apply_fast_shape_transition(
                oid,
                expected_proto,
                from_shape,
                to_shape,
                value,
            );
        }
        false
    }

    /// Updates a write inline cache entry after a slow-path property store.
    #[cold]
    pub fn update_write(
        &mut self,
        heap: &Heap,
        oid: ObjId,
        from_shape: u32,
        key_id: StrId,
        ic: &ShapeIc,
    ) {
        if matches!(
            *self,
            Self::TransitionStore {
                proto_set_version,
                ..
            } if proto_set_version != heap.proto_set_version
        ) {
            *self = Self::Uninit;
        }
        let obj = heap.get_object(oid);
        let to_shape = obj.shape_id;
        if to_shape == from_shape {
            if ic.shape_id == from_shape {
                *self = Self::OwnSlot {
                    shape_id: ic.shape_id,
                    slot: ic.slot,
                };
            }
            return;
        }
        if !obj.is_fast_shape()
            || heap.shapes.lookup_transition(from_shape, key_id) != Some(to_shape)
        {
            return;
        }
        let expected_proto = obj.prototype;
        let mut cur = expected_proto;
        let mut depth = 0usize;
        while let Some(pid) = cur.as_obj_id() {
            if depth >= 64 {
                return;
            }
            depth += 1;
            let proto = heap.get_object(pid);
            if proto.may_intercept_proto_set_of(PropKey::Str(key_id)) {
                return;
            }
            cur = proto.prototype;
        }
        if !cur.is_null() {
            return;
        }
        *self = Self::TransitionStore {
            proto_set_version: heap.proto_set_version,
            expected_proto: expected_proto.as_obj_id(),
            from_shape,
            to_shape,
        };
    }
}

/// The error of `super()` when the `this` binding is already initialized (ECMA-262
/// BindThisValue).
#[cold]
fn super_called_twice() -> JsError {
    JsError::reference_error("Super constructor may only be called once")
}

/// The error of reading `this` in a derived constructor before `super()` (ECMA-262
/// GetThisBinding).
#[cold]
fn this_before_super() -> JsError {
    JsError::reference_error("Must call super constructor in derived class before accessing 'this'")
}
