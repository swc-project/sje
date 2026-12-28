//! Cranelift IR lowering from SJE register bytecode to native machine code,
//! including inline array/shape-IC fast paths and unboxed `i32` specialization
//! for pure numeric functions.

#[cfg(debug_assertions)]
use std::cell::Cell;
use std::{
    cell::RefCell,
    sync::{Arc, OnceLock},
};

use cranelift_codegen::{
    Context,
    control::ControlPlane,
    ir::{
        AbiParam, Block, BlockArg, Endianness, FuncRef, Function, InstBuilder, MachMemFlags,
        Signature, StackSlot, StackSlotData, StackSlotKind, Value,
        condcodes::{FloatCC, IntCC},
        types,
    },
    isa::{self, TargetFrontendConfig, TargetIsa},
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{FuncId as ClFuncId, Linkage, Module, ModuleReloc};
use sje_compiler::{CompiledModule, ConstValue, FunctionProto, Instr};
use sje_runtime::{
    FOR_IN_DENSE_ARRAY, FastArrayView, FastObjectView, NativeRootFrame, ShapeIc, UpvalueCell,
    UpvalueId,
};
use sje_value::{
    ARRAY_TAG, BIGINT_TAG, CANONICAL_NAN_BITS, ERROR_TAG, FUNCTION_TAG, INT_TAG, JsValue, MAP_TAG,
    NATIVE_FN_TAG, OBJECT_TAG, SET_TAG, SPECIAL_TAG, STRING_TAG, SYMBOL_TAG, TAG_MASK, TAG_SHIFT,
};

use sje_aot_rt::{ARRAY_PUSH_MISS_SENTINEL, AotContext, EXCEPTION_SENTINEL, LocalBufState};
use target_lexicon::{Architecture, Triple};

use crate::liveness::{LivenessScratch, RegSetTable};

pub use sje_aot_rt::MAX_DIRECT_ARITY;

/// Sentinel returned by unboxed `i32` specialized twins to trigger fallback
/// into the general NaN-boxed function body on integer overflow or `-0.0`.
/// Normal `i32` results are zero-extended (`uextend`), so bit 63 is 0 (`>= 0`)
/// and any negative `i64` signals deoptimization.
const I32_DEOPT_SENTINEL: i64 = -1;

/// Arithmetic-shifted `INT_TAG` (`(INT_TAG as i64) >> TAG_SHIFT == -15`),
/// allowing single-instruction tag checks without 64-bit immediates.
const INT_TAG_SHIFTED: i64 = (INT_TAG as i64) >> TAG_SHIFT;

// Compile-time layout assertions guaranteeing Cranelift's hardcoded struct offsets.
const _: () = {
    assert!(TAG_MASK == !((1u64 << TAG_SHIFT) - 1));
    assert!(core::mem::size_of::<ShapeIc>() == 8);
    assert!(core::mem::offset_of!(ShapeIc, shape_id) == 0);
    assert!(core::mem::offset_of!(ShapeIc, slot) == 4);
    assert!(core::mem::offset_of!(FastArrayView, data) == 0);
    assert!(core::mem::offset_of!(FastArrayView, len) == core::mem::size_of::<usize>());
    assert!(core::mem::size_of::<FastArrayView>().is_power_of_two());
    assert!(core::mem::offset_of!(LocalBufState, data) == 0);
    assert!(core::mem::offset_of!(LocalBufState, cap) == core::mem::size_of::<usize>());
    assert!(core::mem::offset_of!(FastObjectView, slots) == 0);
    assert!(core::mem::offset_of!(FastObjectView, shape_id) == core::mem::size_of::<usize>());
    assert!(core::mem::offset_of!(FastObjectView, flags) == core::mem::size_of::<usize>() + 4);
    assert!(core::mem::size_of::<FastObjectView>() == core::mem::size_of::<usize>() + 8);
    assert!(core::mem::offset_of!(AotContext, consts_ptr) == 2 * core::mem::size_of::<usize>());
    assert!(
        core::mem::offset_of!(AotContext, fast_arrays_ptr) == 4 * core::mem::size_of::<usize>()
    );
    assert!(
        core::mem::offset_of!(AotContext, fast_objects_ptr) == 5 * core::mem::size_of::<usize>()
    );
    assert!(core::mem::offset_of!(AotContext, ics_ptrs) == 6 * core::mem::size_of::<usize>());
    assert!(
        core::mem::offset_of!(AotContext, native_roots_head) == 7 * core::mem::size_of::<usize>()
    );
    assert!(
        core::mem::offset_of!(AotContext, alloc_since_gc_ptr) == 8 * core::mem::size_of::<usize>()
    );
    assert!(
        core::mem::offset_of!(AotContext, gc_threshold_ptr) == 9 * core::mem::size_of::<usize>()
    );
    assert!(core::mem::offset_of!(AotContext, upvalues_ptr) == 10 * core::mem::size_of::<usize>());
    assert!(core::mem::size_of::<UpvalueCell>() == 8);
    assert!(core::mem::offset_of!(UpvalueCell, value) == 0);
    assert!(core::mem::size_of::<UpvalueId>() == 4);
    assert!(core::mem::offset_of!(NativeRootFrame, prev) == 0);
    assert!(core::mem::offset_of!(NativeRootFrame, len) == core::mem::size_of::<usize>());
    assert!(core::mem::size_of::<NativeRootFrame>() == 2 * core::mem::size_of::<usize>());
};

/// Returns `true` if native code for `instr` can call into the runtime in a way
/// that runs JavaScript, and so can collect garbage.
fn may_run_js(instr: Instr) -> bool {
    matches!(
        instr,
        Instr::Add { .. }
            | Instr::AddIntImm { .. }
            | Instr::Sub { .. }
            | Instr::SubIntImm { .. }
            | Instr::Mul { .. }
            | Instr::Div { .. }
            | Instr::Rem { .. }
            | Instr::Pow { .. }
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
            | Instr::Eq { .. }
            | Instr::Ne { .. }
            | Instr::Lt { .. }
            | Instr::Le { .. }
            | Instr::Gt { .. }
            | Instr::Ge { .. }
            | Instr::LtJumpFalse { .. }
            | Instr::LeJumpFalse { .. }
            | Instr::LtIntImmJumpFalse { .. }
            | Instr::In { .. }
            | Instr::InstanceOf { .. }
            | Instr::ArraySpread { .. }
            // Copying the source properties runs its getters and `Proxy` traps.
            | Instr::ObjectSpread { .. }
            | Instr::GetProp { .. }
            | Instr::SetProp { .. }
            | Instr::GetElem { .. }
            | Instr::SetElem { .. }
            | Instr::DefineOwnProp { .. }
            | Instr::DefineDataProp { .. }
            | Instr::ToPropKey { .. }
            | Instr::ToElemKey { .. }
            | Instr::DeleteElem { .. }
            | Instr::ObjectKeys { .. }
            // The check of a key that a `Proxy` can own runs its traps.
            | Instr::ForInHas { .. }
            // A global binding can be an accessor property of the global object.
            | Instr::GetGlobal { .. }
            | Instr::SetGlobal { .. }
            | Instr::InitGlobal { .. }
            | Instr::CallKnown { .. }
            | Instr::Call { .. }
            | Instr::DirectEval { .. }
            | Instr::CallMethod { .. }
            | Instr::CallSpread { .. }
            | Instr::Construct { .. }
            | Instr::ConstructSpread { .. }
    )
}

/// Returns `true` if `instr` at `pc` is a backward branch (a loop back-edge)
/// where native code polls the GC threshold.
#[inline]
fn is_backward_jump(pc: usize, instr: Instr) -> bool {
    instr_jump_target(instr).is_some_and(|target| target as usize <= pc)
}

/// Returns `true` if native code for `instr` at `pc` can collect garbage,
/// either by invoking JavaScript or by polling the GC threshold on a backward
/// branch.
#[inline]
fn may_gc(pc: usize, instr: Instr) -> bool {
    may_run_js(instr) || is_backward_jump(pc, instr)
}

/// GC root frame of one activation of a NaN-boxed native function.
///
/// The garbage collector cannot see values in Cranelift variables. Before each
/// runtime call that can run JavaScript or each loop back-edge GC safepoint,
/// the function stores the registers that the instruction reads or that are
/// live after it (except known non-heap values and caller-rooted
/// arguments/`this`) into this [`NativeRootFrame`] in ascending register order.
/// When every such point has an empty root set, no frame is allocated or linked.
struct RootFrame<'a> {
    slot: Option<StackSlot>,
    /// The address of the heap's root frame list head and its value at function
    /// entry, when the function can link a [`ThisRoot`] frame. Unlinking
    /// restores this value, which also removes that frame.
    entry_head: Option<(Value, Value)>,
    vars: &'a [Variable],
    ptr_ty: types::Type,
    head_offset: i32,
    /// Registers to root for a runtime call or GC poll made by each instruction.
    /// `None` when no instruction needs to spill any roots, so the frame is not linked.
    call_roots: Option<&'a RegSetTable>,
    /// Values of the registers to root for the instruction being lowered.
    ///
    /// [`RootFrame::begin`] reads them in the block where the instruction
    /// starts. Reading them again in each slow-path block would add a block
    /// parameter per register to that block.
    values: RefCell<&'a mut Vec<Value>>,
    #[cfg(debug_assertions)]
    capacity: usize,
    #[cfg(debug_assertions)]
    current_may_gc: Cell<bool>,
}

impl<'a> RootFrame<'a> {
    const HEADER: i32 = core::mem::size_of::<NativeRootFrame>() as i32;
    const PREV: i32 = core::mem::offset_of!(NativeRootFrame, prev) as i32;
    const LEN: i32 = core::mem::offset_of!(NativeRootFrame, len) as i32;

    fn new(
        b: &mut FunctionBuilder<'_>,
        call_roots: Option<&'a RegSetTable>,
        max_call_roots: usize,
        entry_head: Option<(Value, Value)>,
        vars: &'a [Variable],
        values: &'a mut Vec<Value>,
        ptr_ty: types::Type,
    ) -> Self {
        values.clear();
        let (slot, call_roots) = if max_call_roots > 0 && call_roots.is_some() {
            let size = Self::HEADER as u32 + (max_call_roots as u32) * 8;
            (
                Some(b.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    size,
                    3,
                ))),
                call_roots,
            )
        } else {
            (None, None)
        };
        Self {
            slot,
            entry_head,
            vars,
            ptr_ty,
            head_offset: 7 * ptr_ty.bytes() as i32,
            call_roots,
            values: RefCell::new(values),
            #[cfg(debug_assertions)]
            capacity: max_call_roots,
            #[cfg(debug_assertions)]
            current_may_gc: Cell::new(false),
        }
    }

    /// Pushes the frame onto the heap's root frame list with zero rooted slots.
    /// Every native caller already roots `this` and the declared arguments.
    fn link(&self, b: &mut FunctionBuilder<'_>, ctx: Value) {
        let Some(slot) = self.slot else {
            return;
        };
        let ptr_ty = self.ptr_ty;
        let head = b
            .ins()
            .load(ptr_ty, MachMemFlags::trusted(), ctx, self.head_offset);
        let prev = b.ins().load(ptr_ty, MachMemFlags::trusted(), head, 0);
        b.ins().stack_store(ptr_ty, prev, slot, Self::PREV);
        let len = b.ins().iconst(ptr_ty, 0);
        b.ins().stack_store(ptr_ty, len, slot, Self::LEN);
        let addr = b.ins().stack_addr(ptr_ty, slot, 0);
        b.ins().store(MachMemFlags::trusted(), addr, head, 0);
    }

    /// Pops the frame from the heap's root frame list. Emit before every return.
    fn unlink(&self, b: &mut FunctionBuilder<'_>, ctx: Value) {
        if let Some((head, entry_head)) = self.entry_head {
            b.ins().store(MachMemFlags::trusted(), entry_head, head, 0);
            return;
        }
        let Some(slot) = self.slot else {
            return;
        };
        let ptr_ty = self.ptr_ty;
        let head = b
            .ins()
            .load(ptr_ty, MachMemFlags::trusted(), ctx, self.head_offset);
        let prev = b.ins().stack_load(ptr_ty, ptr_ty, slot, Self::PREV);
        b.ins().store(MachMemFlags::trusted(), prev, head, 0);
    }

    /// Clears cached root values without reading Cranelift variables when the
    /// current instruction is statically known not to trigger GC.
    fn skip(&self, pc: usize, instr: Instr) {
        #[cfg(debug_assertions)]
        self.current_may_gc.set(may_gc(pc, instr));
        #[cfg(not(debug_assertions))]
        let _ = (pc, instr);
        self.values.borrow_mut().clear();
    }

    /// Reads the registers that runtime calls or GC polls of the instruction
    /// at `pc` root. Call at the start of each instruction.
    fn begin(&self, b: &mut FunctionBuilder<'_>, pc: usize, instr: Instr) {
        #[cfg(debug_assertions)]
        self.current_may_gc.set(may_gc(pc, instr));
        let Some(call_roots) = self.call_roots else {
            return;
        };
        let mut values = self.values.borrow_mut();
        values.clear();
        if may_gc(pc, instr) {
            for r in call_roots.iter_row(pc, self.vars.len()) {
                values.push(b.use_var(self.vars[r]));
            }
        }
    }

    /// Stores the registers to root for the current instruction into the
    /// frame. Emit before each runtime call that can run JavaScript.
    fn spill(&self, b: &mut FunctionBuilder<'_>) {
        #[cfg(debug_assertions)]
        debug_assert!(
            self.current_may_gc.get(),
            "spill for instruction where may_gc is false"
        );
        let Some(slot) = self.slot else {
            debug_assert!(self.values.borrow().is_empty());
            return;
        };
        let values = self.values.borrow();
        if values.is_empty() {
            // The frame holds only values of earlier spills, which stay valid
            // because every collection marks them.
            return;
        }
        #[cfg(debug_assertions)]
        debug_assert!(values.len() <= self.capacity);
        let ptr_ty = self.ptr_ty;
        let frame = b.ins().stack_addr(ptr_ty, slot, 0);
        let mut count = 0;
        for &v in values.iter() {
            b.ins()
                .store(MachMemFlags::trusted(), v, frame, Self::HEADER + count * 8);
            count += 1;
        }
        let len = b.ins().iconst(ptr_ty, i64::from(count));
        b.ins()
            .store(MachMemFlags::trusted(), len, frame, Self::LEN);
    }

    /// Stores the registers to root for a cold GC safepoint.
    ///
    /// Unlike [`Self::spill`], when the root set is empty and a frame is
    /// linked, this writes `len = 0` so dead objects from earlier spills in the
    /// same function can be collected.
    fn spill_for_gc_poll(&self, b: &mut FunctionBuilder<'_>) {
        #[cfg(debug_assertions)]
        debug_assert!(
            self.current_may_gc.get(),
            "spill_for_gc_poll for instruction where may_gc is false"
        );
        let Some(slot) = self.slot else {
            debug_assert!(self.values.borrow().is_empty());
            return;
        };
        let values = self.values.borrow();
        #[cfg(debug_assertions)]
        debug_assert!(values.len() <= self.capacity);
        let ptr_ty = self.ptr_ty;
        let frame = b.ins().stack_addr(ptr_ty, slot, 0);
        let mut count = 0;
        for &v in values.iter() {
            b.ins()
                .store(MachMemFlags::trusted(), v, frame, Self::HEADER + count * 8);
            count += 1;
        }
        let len = b.ins().iconst(ptr_ty, i64::from(count));
        b.ins()
            .store(MachMemFlags::trusted(), len, frame, Self::LEN);
    }

    /// Spills like [`RootFrame::spill`], but only when an operand is an object.
    ///
    /// Numeric and string conversion helpers run JavaScript only through
    /// `ToPrimitive` on an object operand, so primitive operands, such as the
    /// floating-point numbers of a numeric loop, skip the stores.
    fn spill_if_object(&self, b: &mut FunctionBuilder<'_>, operands: &[Value]) {
        #[cfg(debug_assertions)]
        debug_assert!(
            self.current_may_gc.get(),
            "spill_if_object for instruction where may_gc is false"
        );
        if self.values.borrow().is_empty() {
            return;
        }
        let mut any_object = None;
        for &v in operands {
            let rel = b.ins().iadd_imm_s(v, (OBJECT_TAG as i64).wrapping_neg());
            let is_object = b.ins().icmp_imm_s(
                IntCC::UnsignedLessThan,
                rel,
                (SYMBOL_TAG - OBJECT_TAG) as i64,
            );
            any_object = Some(match any_object {
                Some(prev) => b.ins().bor(prev, is_object),
                None => is_object,
            });
        }
        let Some(any_object) = any_object else {
            return;
        };
        let spill_blk = b.create_block();
        b.set_cold_block(spill_blk);
        let call_blk = b.create_block();
        b.ins().brif(any_object, spill_blk, &[], call_blk, &[]);
        b.switch_to_block(spill_blk);
        self.spill(b);
        b.ins().jump(call_blk, &[]);
        b.switch_to_block(call_blk);
    }
}

// `RootFrame::spill_if_object` treats the tags from `OBJECT_TAG` up to, but not
// including, `SYMBOL_TAG` as objects.
const _: () = {
    assert!(OBJECT_TAG < ARRAY_TAG && ARRAY_TAG < FUNCTION_TAG);
    assert!(FUNCTION_TAG < NATIVE_FN_TAG && NATIVE_FN_TAG < MAP_TAG);
    assert!(MAP_TAG < SET_TAG && SET_TAG < ERROR_TAG && ERROR_TAG < SYMBOL_TAG);
    assert!(STRING_TAG < OBJECT_TAG && SYMBOL_TAG < BIGINT_TAG);
};

/// Returns `true` if `proto` can be compiled directly to Cranelift native code.
pub fn is_native_eligible(module: &CompiledModule, proto: &FunctionProto) -> bool {
    if !proto.handlers.is_empty()
        || proto.num_local_cells > 0
        || proto.has_rest
        || proto.uses_arguments
        || proto.is_generator
        || proto.is_async
        || proto.arity > MAX_DIRECT_ARITY
    {
        return false;
    }
    for instr in &proto.code {
        match *instr {
            Instr::MakeClosure { proto_id, .. }
                if !module.functions[proto_id as usize].upvalues.is_empty()
                    || arrow_uses_super_property(module, proto_id) =>
            {
                return false;
            }
            Instr::GetUpval { idx, .. } | Instr::SetUpval { idx, .. }
                if (idx as usize) >= proto.upvalues.len() =>
            {
                return false;
            }
            Instr::GetGlobalOrUndef { .. }
            | Instr::DeleteGlobal { .. }
            | Instr::ReboxLocalCell { .. }
            | Instr::LoadEmpty { .. }
            | Instr::CheckTdz { .. }
            | Instr::LoadNewTarget { .. }
            | Instr::LoadArguments { .. }
            | Instr::FreezeObject { .. }
            | Instr::GetTemplateObject { .. }
            | Instr::SetHomeObject { .. }
            | Instr::SetSuperCtor { .. }
            | Instr::SetFieldInit { .. }
            | Instr::DefineMethod { .. }
            | Instr::SuperCall { .. }
            | Instr::SuperCallFrom { .. }
            | Instr::GetSuperProp { .. }
            | Instr::GetSuperElem { .. }
            | Instr::GetSuperBase { .. }
            | Instr::GetSuperRef { .. }
            | Instr::SetSuperRef { .. }
            | Instr::AllocPrivateBrand { .. }
            | Instr::DefinePrivate { .. }
            | Instr::GetPrivate { .. }
            | Instr::SetPrivate { .. }
            | Instr::HasPrivate { .. }
            | Instr::EnterWith { .. }
            | Instr::GetWithBinding { .. }
            | Instr::SetWithBinding { .. }
            | Instr::ResolveWith { .. }
            | Instr::Dispose { .. }
            | Instr::AddDisposable { .. }
            | Instr::MakeSuppressedError { .. }
            | Instr::ObjectRest { .. }
            | Instr::NewDecoratorContext { .. }
            | Instr::RunInitializers { .. }
            | Instr::CloseDecoratorContext { .. }
            | Instr::ThrowTypeError { .. }
            | Instr::ThrowReferenceError { .. }
            | Instr::CallWithThis { .. }
            | Instr::GetIterator { .. }
            | Instr::IterStep { .. }
            | Instr::IterClose { .. }
            | Instr::Yield { .. }
            | Instr::Await { .. }
            | Instr::NewRegExp { .. }
            | Instr::NewRegExpUtf16 { .. }
            | Instr::ImportModule { .. }
            | Instr::DynamicImport { .. }
            | Instr::DynamicImportSource { .. }
            | Instr::DynamicImportDefer { .. }
            | Instr::LoadImportMeta { .. }
            | Instr::ExportBinding { .. }
            | Instr::ReexportBinding { .. }
            | Instr::ExportStar { .. } => return false,
            _ => {}
        }
    }
    true
}

/// Returns `true` if the function `proto_id` is an arrow function that uses a `super`
/// property, directly or through a nested arrow function.
///
/// Such an arrow function takes its [[HomeObject]] from the closure that creates it, which
/// only the VM tracks, so the creating function must run in the VM.
fn arrow_uses_super_property(module: &CompiledModule, proto_id: u32) -> bool {
    let proto = &module.functions[proto_id as usize];
    proto.is_arrow
        && proto.code.iter().any(|instr| match *instr {
            Instr::GetSuperProp { .. }
            | Instr::GetSuperElem { .. }
            | Instr::GetSuperBase { .. } => true,
            Instr::MakeClosure { proto_id, .. } => arrow_uses_super_property(module, proto_id),
            _ => false,
        })
}

/// Returns `true` if `proto` statically uses floating-point values via division
/// or floating-point constant loads.
fn proto_uses_floats(compiled: &CompiledModule, proto: &FunctionProto) -> bool {
    proto.code.iter().any(|instr| match *instr {
        Instr::Div { .. } => true,
        Instr::LoadConst { idx, .. } => matches!(
            compiled.constants.get(idx as usize),
            Some(ConstValue::Float(_))
        ),
        _ => false,
    })
}

/// Checks whether `proto`'s bytecode body uses only pure integer instructions
/// (assuming `proto` has already been verified by [`is_native_eligible`]).
pub(crate) fn is_pure_int_body(proto_id: u32, proto: &FunctionProto) -> bool {
    if proto_id == 0 || proto.arity == 0 || !proto.upvalues.is_empty() {
        return false;
    }
    for &instr in &proto.code {
        match instr {
            Instr::LoadInt { .. }
            | Instr::Move { .. }
            | Instr::ToNumeric { .. }
            | Instr::Add { .. }
            | Instr::AddIntImm { .. }
            | Instr::Sub { .. }
            | Instr::SubIntImm { .. }
            | Instr::Mul { .. }
            | Instr::BitAnd { .. }
            | Instr::BitOr { .. }
            | Instr::BitXor { .. }
            | Instr::Shl { .. }
            | Instr::Shr { .. }
            | Instr::BitNot { .. }
            | Instr::Inc { .. }
            | Instr::Dec { .. }
            | Instr::Neg { .. }
            | Instr::Jump { .. }
            | Instr::LtJumpFalse { .. }
            | Instr::LeJumpFalse { .. }
            | Instr::LtIntImmJumpFalse { .. }
            | Instr::Return { .. }
            | Instr::Nop => {}
            Instr::CallKnown {
                proto_id: target,
                argc,
                ..
            } if target == proto_id && argc == proto.arity => {}
            _ => return false,
        }
    }
    true
}

/// Returns `true` if `proto` contains a backward branch (a loop).
pub(crate) fn has_backward_jump(proto: &FunctionProto) -> bool {
    proto
        .code
        .iter()
        .enumerate()
        .any(|(pc, &instr)| is_backward_jump(pc, instr))
}

/// Returns `true` if `instr` unconditionally invokes a JS call or runtime
/// allocation helper on its fast path.
#[inline]
fn is_loop_call_instr(instr: Instr) -> bool {
    matches!(
        instr,
        Instr::Call { .. }
            | Instr::CallKnown { .. }
            | Instr::CallMethod { .. }
            | Instr::CallSpread { .. }
            | Instr::Construct { .. }
            | Instr::ConstructSpread { .. }
            | Instr::NewObject { .. }
            | Instr::NewArray { .. }
            | Instr::ArrayPush { .. }
            | Instr::ArraySpread { .. }
            | Instr::ObjectSpread { .. }
            | Instr::MakeClosure { .. }
    )
}

/// Returns `true` if `proto` (when lowered by [`lower_function`]) should use
/// [`CompileProfile::NoOptIon`] rather than full e-graph optimization:
/// - Loop-free non-entry functions (constructors, methods, closures, helpers).
/// - Looping functions where every loop contains a fast-path call or allocation.
/// - Non-float looping functions with at least one call/allocation loop.
pub(crate) fn should_use_noopt_ion(compiled: &CompiledModule, proto: &FunctionProto) -> bool {
    let mut has_loop = false;
    let mut any_call_loop = false;
    let mut all_call_loops = true;
    for (pc, &instr) in proto.code.iter().enumerate() {
        if let Some(target) = instr_jump_target(instr)
            && (target as usize) <= pc
        {
            has_loop = true;
            if proto.code[target as usize..=pc]
                .iter()
                .any(|&inner| is_loop_call_instr(inner))
            {
                any_call_loop = true;
            } else {
                all_call_loops = false;
            }
        }
    }
    !has_loop || all_call_loops || (any_call_loop && !proto_uses_floats(compiled, proto))
}

/// Returns `true` if a non-escaping, non-loop-called function whose loops all
/// combine a statically known string concatenation with a general runtime
/// method call should use [`CompileProfile::Fast`] (single-pass register
/// allocation) instead of [`CompileProfile::NoOptIon`].
///
/// Expects `known` to have already run [`KnownValScratch::analyze`] on `proto`.
fn should_use_fast_string_loop(
    compiled: &CompiledModule,
    proto: &FunctionProto,
    called_in_loop_or_escaped: bool,
    has_loop: bool,
    known: &mut KnownValScratch,
) -> bool {
    !called_in_loop_or_escaped
        && has_loop
        && known.every_loop_has_string_concat_and_method_call(compiled, proto)
}

#[cfg(test)]
pub(crate) fn should_use_fast_string_loop_profile(
    compiled: &CompiledModule,
    proto: &FunctionProto,
    called_in_loop_or_escaped: bool,
) -> bool {
    let has_loop = has_backward_jump(proto);
    if called_in_loop_or_escaped || !has_loop {
        return false;
    }
    let mut is_block = vec![false; proto.code.len()];
    for &instr in &proto.code {
        if let Some(t) = instr_jump_target(instr)
            && (t as usize) < is_block.len()
        {
            is_block[t as usize] = true;
        }
    }
    let mut known = KnownValScratch::default();
    known.analyze_with_targets(proto, &compiled.constants, |pc| is_block[pc]);
    should_use_fast_string_loop(
        compiled,
        proto,
        called_in_loop_or_escaped,
        has_loop,
        &mut known,
    )
}

/// Returns `true` if `proto` is a pure field-initializer constructor whose
/// `new` calls are intercepted at runtime by `try_construct_pure_ctor_fast`.
///
/// Mirrors `PureCtorFastPath::analyze` in `sje_vm` without heap allocations so
/// AOT can lower these rarely-entered bodies with `cold_fallback` and
/// `CompileProfile::Fast`.
pub(crate) fn is_pure_ctor_proto(compiled: &CompiledModule, proto: &FunctionProto) -> bool {
    const MAX_PURE_CTOR_FIELDS: usize = 4;
    const MAX_PURE_CTOR_REGS: usize = 32;
    const MAX_PURE_CTOR_CODE_LEN: usize = 32;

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
        || has_backward_jump(proto)
    {
        return false;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RegState {
        Unknown,
        This,
        Arg,
        NonObjConst,
    }

    let num_regs = proto.num_regs as usize;
    let arity = proto.arity as usize;
    let mut regs = [RegState::Unknown; MAX_PURE_CTOR_REGS];
    regs[..arity].fill(RegState::Arg);
    regs[arity..num_regs].fill(RegState::NonObjConst);

    let mut keys = [""; MAX_PURE_CTOR_FIELDS];
    let mut field_count = 0usize;

    for &instr in &proto.code {
        match instr {
            // Pure constructors run with a new object as `this`.
            Instr::Nop | Instr::CoerceThis => {}
            Instr::LoadThis { dst } => {
                let d = dst as usize;
                if d >= num_regs {
                    return false;
                }
                regs[d] = RegState::This;
            }
            Instr::Move { dst, src } => {
                let (d, s) = (dst as usize, src as usize);
                if d >= num_regs || s >= num_regs {
                    return false;
                }
                regs[d] = regs[s];
            }
            Instr::LoadUndef { dst }
            | Instr::LoadNull { dst }
            | Instr::LoadTrue { dst }
            | Instr::LoadFalse { dst }
            | Instr::LoadInt { dst, .. } => {
                let d = dst as usize;
                if d >= num_regs {
                    return false;
                }
                regs[d] = RegState::NonObjConst;
            }
            Instr::LoadConst { dst, idx } => {
                let d = dst as usize;
                let Some(cval) = compiled.constants.get(idx as usize) else {
                    return false;
                };
                let is_non_obj = matches!(
                    cval,
                    ConstValue::Int(_)
                        | ConstValue::Float(_)
                        | ConstValue::Str(_)
                        | ConstValue::Utf16(_)
                        | ConstValue::Bool(_)
                        | ConstValue::Null
                        | ConstValue::Undefined
                        | ConstValue::BigInt(_)
                );
                if d >= num_regs || !is_non_obj {
                    return false;
                }
                regs[d] = RegState::NonObjConst;
            }
            Instr::SetProp { obj, key, val, .. } => {
                let (o, v) = (obj as usize, val as usize);
                if o >= num_regs || v >= num_regs || regs[o] != RegState::This {
                    return false;
                }
                if field_count >= MAX_PURE_CTOR_FIELDS {
                    return false;
                }
                let Some(key_str) = compiled.strings.get(key as usize).map(String::as_str) else {
                    return false;
                };
                if key_str == "__proto__" || keys[..field_count].contains(&key_str) {
                    return false;
                }
                if !matches!(regs[v], RegState::Arg | RegState::NonObjConst) {
                    return false;
                }
                keys[field_count] = key_str;
                field_count += 1;
            }
            Instr::Return { val } => {
                let v = val as usize;
                return v < num_regs
                    && field_count > 0
                    && matches!(regs[v], RegState::This | RegState::NonObjConst);
            }
            _ => return false,
        }
    }

    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PureF64RegTy {
    Invalid,
    F64,
    Bool,
}

struct PureF64Plan {
    entry_states: Vec<Option<Vec<PureF64RegTy>>>,
    is_target: Vec<bool>,
    reg_uses_f64: Vec<bool>,
    reg_uses_bool: Vec<bool>,
}

/// Analyzes whether `proto`'s bytecode body is a pure numeric/boolean looping
/// function that can be lowered directly to an unboxed `f64` twin without
/// NaN-boxing, tag checks, or deoptimization.
fn analyze_pure_f64_body(
    compiled: &CompiledModule,
    proto_id: u32,
    proto: &FunctionProto,
) -> Option<PureF64Plan> {
    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;
    let arity = proto.arity as usize;
    if proto_id == 0
        || !proto.upvalues.is_empty()
        || code_len == 0
        || num_regs < arity
        || !proto_uses_floats(compiled, proto)
        || !has_backward_jump(proto)
    {
        return None;
    }

    let mut is_target = vec![false; code_len];
    is_target[0] = true;
    for &instr in &proto.code {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            if t >= code_len {
                return None;
            }
            is_target[t] = true;
        }
    }

    let mut entry_states: Vec<Option<Vec<PureF64RegTy>>> = vec![None; code_len];
    let mut init_state = vec![PureF64RegTy::Invalid; num_regs];
    let mut reg_uses_f64 = vec![false; num_regs];
    let mut reg_uses_bool = vec![false; num_regs];
    for r in 0..arity {
        init_state[r] = PureF64RegTy::F64;
        reg_uses_f64[r] = true;
    }
    entry_states[0] = Some(init_state);
    let mut worklist = vec![0usize];

    let merge_into = |target_pc: usize,
                      state: &[PureF64RegTy],
                      entry_states: &mut [Option<Vec<PureF64RegTy>>],
                      worklist: &mut Vec<usize>| {
        match &mut entry_states[target_pc] {
            None => {
                entry_states[target_pc] = Some(state.to_vec());
                worklist.push(target_pc);
            }
            Some(existing) => {
                let mut changed = false;
                for (dst, &src) in existing.iter_mut().zip(state.iter()) {
                    if *dst != src && *dst != PureF64RegTy::Invalid {
                        *dst = PureF64RegTy::Invalid;
                        changed = true;
                    }
                }
                if changed {
                    worklist.push(target_pc);
                }
            }
        }
    };

    let set_reg =
        |state: &mut [PureF64RegTy], uses: &mut [bool], dst: u16, ty: PureF64RegTy| -> Option<()> {
            let idx = dst as usize;
            *state.get_mut(idx)? = ty;
            uses[idx] = true;
            Some(())
        };

    while let Some(start_pc) = worklist.pop() {
        let mut state = entry_states[start_pc].clone().unwrap();
        let mut pc = start_pc;
        loop {
            if pc >= code_len {
                // Falling off the end implicitly returns `undefined`.
                return None;
            }
            if pc > start_pc && is_target[pc] {
                merge_into(pc, &state, &mut entry_states, &mut worklist);
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { dst, .. } => {
                    set_reg(&mut state, &mut reg_uses_f64, dst, PureF64RegTy::F64)?;
                }
                Instr::LoadConst { dst, idx } => match compiled.constants.get(idx as usize)? {
                    ConstValue::Int(_) | ConstValue::Float(_) => {
                        set_reg(&mut state, &mut reg_uses_f64, dst, PureF64RegTy::F64)?;
                    }
                    ConstValue::Bool(_) => {
                        set_reg(&mut state, &mut reg_uses_bool, dst, PureF64RegTy::Bool)?;
                    }
                    _ => return None,
                },
                Instr::LoadTrue { dst } | Instr::LoadFalse { dst } => {
                    set_reg(&mut state, &mut reg_uses_bool, dst, PureF64RegTy::Bool)?;
                }
                Instr::ToNumeric { dst, src } => {
                    if *state.get(src as usize)? != PureF64RegTy::F64 {
                        return None;
                    }
                    set_reg(&mut state, &mut reg_uses_f64, dst, PureF64RegTy::F64)?;
                }
                Instr::Move { dst, src } => match *state.get(src as usize)? {
                    PureF64RegTy::F64 => {
                        set_reg(&mut state, &mut reg_uses_f64, dst, PureF64RegTy::F64)?;
                    }
                    PureF64RegTy::Bool => {
                        set_reg(&mut state, &mut reg_uses_bool, dst, PureF64RegTy::Bool)?;
                    }
                    PureF64RegTy::Invalid => return None,
                },
                Instr::Add { dst, lhs, rhs }
                | Instr::Sub { dst, lhs, rhs }
                | Instr::Mul { dst, lhs, rhs }
                | Instr::Div { dst, lhs, rhs } => {
                    if *state.get(lhs as usize)? != PureF64RegTy::F64
                        || *state.get(rhs as usize)? != PureF64RegTy::F64
                    {
                        return None;
                    }
                    set_reg(&mut state, &mut reg_uses_f64, dst, PureF64RegTy::F64)?;
                }
                Instr::AddIntImm { dst, lhs, .. } | Instr::SubIntImm { dst, lhs, .. } => {
                    if *state.get(lhs as usize)? != PureF64RegTy::F64 {
                        return None;
                    }
                    set_reg(&mut state, &mut reg_uses_f64, dst, PureF64RegTy::F64)?;
                }
                Instr::Inc { reg } | Instr::Dec { reg } => {
                    if *state.get(reg as usize)? != PureF64RegTy::F64 {
                        return None;
                    }
                    set_reg(&mut state, &mut reg_uses_f64, reg, PureF64RegTy::F64)?;
                }
                Instr::Neg { dst, src } => {
                    if *state.get(src as usize)? != PureF64RegTy::F64 {
                        return None;
                    }
                    set_reg(&mut state, &mut reg_uses_f64, dst, PureF64RegTy::F64)?;
                }
                Instr::Not { dst, src } => {
                    if *state.get(src as usize)? == PureF64RegTy::Invalid {
                        return None;
                    }
                    set_reg(&mut state, &mut reg_uses_bool, dst, PureF64RegTy::Bool)?;
                }
                Instr::Lt { dst, lhs, rhs }
                | Instr::Le { dst, lhs, rhs }
                | Instr::Gt { dst, lhs, rhs }
                | Instr::Ge { dst, lhs, rhs } => {
                    if *state.get(lhs as usize)? != PureF64RegTy::F64
                        || *state.get(rhs as usize)? != PureF64RegTy::F64
                    {
                        return None;
                    }
                    set_reg(&mut state, &mut reg_uses_bool, dst, PureF64RegTy::Bool)?;
                }
                Instr::StrictEq { dst, lhs, rhs } | Instr::StrictNe { dst, lhs, rhs } => {
                    if *state.get(lhs as usize)? == PureF64RegTy::Invalid
                        || *state.get(rhs as usize)? == PureF64RegTy::Invalid
                    {
                        return None;
                    }
                    set_reg(&mut state, &mut reg_uses_bool, dst, PureF64RegTy::Bool)?;
                }
                Instr::Jump { target } => {
                    merge_into(target as usize, &state, &mut entry_states, &mut worklist);
                    break;
                }
                Instr::JumpIfFalse { cond, target } | Instr::JumpIfTrue { cond, target } => {
                    if *state.get(cond as usize)? == PureF64RegTy::Invalid {
                        return None;
                    }
                    merge_into(target as usize, &state, &mut entry_states, &mut worklist);
                }
                Instr::LtJumpFalse { lhs, rhs, target }
                | Instr::LeJumpFalse { lhs, rhs, target } => {
                    if *state.get(lhs as usize)? != PureF64RegTy::F64
                        || *state.get(rhs as usize)? != PureF64RegTy::F64
                    {
                        return None;
                    }
                    merge_into(target as usize, &state, &mut entry_states, &mut worklist);
                }
                Instr::LtIntImmJumpFalse { lhs, target, .. } => {
                    if *state.get(lhs as usize)? != PureF64RegTy::F64 {
                        return None;
                    }
                    merge_into(target as usize, &state, &mut entry_states, &mut worklist);
                }
                Instr::Return { val } => {
                    if *state.get(val as usize)? != PureF64RegTy::F64 {
                        return None;
                    }
                    break;
                }
                Instr::Nop => {}
                _ => return None,
            }
            pc += 1;
        }
    }

    Some(PureF64Plan {
        entry_states,
        is_target,
        reg_uses_f64,
        reg_uses_bool,
    })
}

/// Returns `true` if `proto` is a pure numeric/boolean looping function
/// eligible for an unboxed `f64` native fast-path twin.
pub fn is_pure_f64_eligible(module: &CompiledModule, proto_id: u32, proto: &FunctionProto) -> bool {
    is_native_eligible(module, proto)
        && !is_pure_int_body(proto_id, proto)
        && analyze_pure_f64_body(module, proto_id, proto).is_some()
}

/// Returns `true` if `proto` is a pure integer-only function (no side effects,
/// no heap allocation, no external calls other than self-recursion) eligible for
/// an unboxed `i32` native fast-path twin with overflow deoptimization fallback.
pub fn is_pure_int_eligible(module: &CompiledModule, proto_id: u32, proto: &FunctionProto) -> bool {
    proto_id != 0
        && proto.arity != 0
        && is_native_eligible(module, proto)
        && is_pure_int_body(proto_id, proto)
}

const MAX_LOCAL_ARRAYS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalElemKind {
    Unknown,
    Bool,
    I32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum I32ArrRegTy {
    Invalid,
    I32,
    Bool,
    LocalArr(u8),
}

#[derive(Clone, Default)]
struct SmallBitSet {
    lo: u64,
    hi: Vec<u64>,
}

impl SmallBitSet {
    #[inline]
    fn clear_and_resize(&mut self, len: usize) {
        self.lo = 0;
        self.hi.clear();
        if len > 64 {
            self.hi.resize((len - 64).div_ceil(64), 0);
        }
    }

    #[inline]
    fn fill_false(&mut self) {
        self.lo = 0;
        self.hi.fill(0);
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        if idx < 64 {
            self.lo |= 1u64 << idx;
        } else {
            let word = (idx - 64) >> 6;
            self.hi[word] |= 1u64 << ((idx - 64) & 63);
        }
    }

    #[inline]
    fn unset(&mut self, idx: usize) {
        if idx < 64 {
            self.lo &= !(1u64 << idx);
        } else {
            let word = (idx - 64) >> 6;
            self.hi[word] &= !(1u64 << ((idx - 64) & 63));
        }
    }

    #[inline]
    fn assign(&mut self, idx: usize, val: bool) {
        if val {
            self.set(idx);
        } else {
            self.unset(idx);
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        if idx < 64 {
            (self.lo & (1u64 << idx)) != 0
        } else {
            let word = (idx - 64) >> 6;
            (self.hi[word] & (1u64 << ((idx - 64) & 63))) != 0
        }
    }
}

struct I32ArrayPlan {
    /// Jump-target slot (`0..target_count`) per PC, or `u32::MAX` if not a target.
    /// PC 0 always occupies slot 0.
    target_slot: Vec<u32>,
    target_count: usize,
    /// Flattened register-type states (`target_count * num_regs`).
    entry_states: Vec<I32ArrRegTy>,
    state_init: SmallBitSet,
    reg_uses_i32: SmallBitSet,
    reg_uses_bool: SmallBitSet,
    reg_written: SmallBitSet,
    obj_arr_slot: Vec<u8>,
    elem_kinds: [LocalElemKind; MAX_LOCAL_ARRAYS],
    num_arrays: usize,
    has_push: bool,
    pc0_targeted: bool,
    multi_return: bool,
}

/// Analyzes whether `proto` is an integer/boolean looping function with
/// non-escaping local dense arrays (`const a = [];`, `a.push(...)`, `a.length`,
/// `a[i]`, `a[i] = ...`) that can be lowered directly to an unboxed `i32`/local
/// buffer twin with deoptimization fallback on overflow or out-of-bounds access.
fn analyze_i32_array_body(
    compiled: &CompiledModule,
    proto_id: u32,
    proto: &FunctionProto,
) -> Option<I32ArrayPlan> {
    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;
    let arity = proto.arity as usize;
    if proto_id == 0
        || !proto.upvalues.is_empty()
        || arity == 0
        || code_len == 0
        || num_regs < arity
        || proto_uses_floats(compiled, proto)
    {
        return None;
    }

    let mut min_backedge_target = usize::MAX;
    let mut new_array_pcs = [0usize; MAX_LOCAL_ARRAYS];
    let mut num_arrays = 0usize;
    let mut return_count = 0u32;

    for (pc, &instr) in proto.code.iter().enumerate() {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            if t >= code_len {
                return None;
            }
            if t <= pc {
                min_backedge_target = min_backedge_target.min(t);
            }
        } else if let Instr::NewArray { count, .. } = instr {
            if count != 0 || num_arrays >= MAX_LOCAL_ARRAYS {
                return None;
            }
            new_array_pcs[num_arrays] = pc;
            num_arrays += 1;
        } else if matches!(instr, Instr::Return { .. }) {
            return_count = return_count.saturating_add(1);
        }
    }

    if num_arrays == 0 || min_backedge_target == usize::MAX {
        return None;
    }
    // Every `NewArray` must precede all loop headers so each slot executes at
    // most once per call and cannot alias a previous iteration's buffer.
    for &arr_pc in &new_array_pcs[..num_arrays] {
        if arr_pc >= min_backedge_target {
            return None;
        }
    }

    let mut target_slot = vec![u32::MAX; code_len];
    target_slot[0] = 0;
    let mut target_count = 1usize;
    let mut pc0_targeted = false;
    for &instr in &proto.code {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            if t == 0 {
                pc0_targeted = true;
            }
            if target_slot[t] == u32::MAX {
                target_slot[t] = target_count as u32;
                target_count += 1;
            }
        }
    }

    let mut entry_states = vec![I32ArrRegTy::Invalid; target_count * num_regs];
    let mut state_init = SmallBitSet::default();
    state_init.clear_and_resize(target_count);
    let mut reg_uses_i32 = SmallBitSet::default();
    reg_uses_i32.clear_and_resize(num_regs);
    let mut reg_uses_bool = SmallBitSet::default();
    reg_uses_bool.clear_and_resize(num_regs);
    let mut reg_written = SmallBitSet::default();
    reg_written.clear_and_resize(num_regs);
    let mut obj_arr_slot = vec![u8::MAX; code_len];
    let mut elem_kinds = [LocalElemKind::Unknown; MAX_LOCAL_ARRAYS];
    let mut has_push = false;

    for (r, slot) in entry_states.iter_mut().enumerate().take(arity) {
        *slot = I32ArrRegTy::I32;
        reg_uses_i32.set(r);
    }
    state_init.set(0);

    let mut state_stack = [I32ArrRegTy::Invalid; 64];
    let mut state_heap = if num_regs > 64 {
        vec![I32ArrRegTy::Invalid; num_regs]
    } else {
        Vec::new()
    };
    let state: &mut [I32ArrRegTy] = if num_regs <= 64 {
        &mut state_stack[..num_regs]
    } else {
        &mut state_heap
    };

    let mut wl_stack = [0usize; 64];
    let mut wl_len = 1usize;
    let mut wl_heap: Vec<usize> = Vec::new();

    let push_wl = |target_pc: usize,
                   wl_stack: &mut [usize; 64],
                   wl_len: &mut usize,
                   wl_heap: &mut Vec<usize>| {
        if *wl_len < wl_stack.len() {
            wl_stack[*wl_len] = target_pc;
            *wl_len += 1;
        } else {
            wl_heap.push(target_pc);
        }
    };

    let merge_into = |target_pc: usize,
                      state: &[I32ArrRegTy],
                      target_slot: &[u32],
                      entry_states: &mut [I32ArrRegTy],
                      state_init: &mut SmallBitSet,
                      wl_stack: &mut [usize; 64],
                      wl_len: &mut usize,
                      wl_heap: &mut Vec<usize>| {
        let slot = target_slot[target_pc] as usize;
        let base = slot * num_regs;
        let dst_slice = &mut entry_states[base..base + num_regs];
        if !state_init.get(slot) {
            dst_slice.copy_from_slice(state);
            state_init.set(slot);
            push_wl(target_pc, wl_stack, wl_len, wl_heap);
        } else {
            let mut changed = false;
            for (dst, &src) in dst_slice.iter_mut().zip(state.iter()) {
                if *dst != src && *dst != I32ArrRegTy::Invalid {
                    *dst = I32ArrRegTy::Invalid;
                    changed = true;
                }
            }
            if changed {
                push_wl(target_pc, wl_stack, wl_len, wl_heap);
            }
        }
    };

    let set_i32 = |state: &mut [I32ArrRegTy],
                   uses: &mut SmallBitSet,
                   written: &mut SmallBitSet,
                   dst: u16|
     -> Option<()> {
        let idx = dst as usize;
        *state.get_mut(idx)? = I32ArrRegTy::I32;
        uses.set(idx);
        written.set(idx);
        Some(())
    };
    let set_bool = |state: &mut [I32ArrRegTy],
                    uses: &mut SmallBitSet,
                    written: &mut SmallBitSet,
                    dst: u16|
     -> Option<()> {
        let idx = dst as usize;
        *state.get_mut(idx)? = I32ArrRegTy::Bool;
        uses.set(idx);
        written.set(idx);
        Some(())
    };

    let unify_elem = |elem_kinds: &mut [LocalElemKind; MAX_LOCAL_ARRAYS],
                      slot: usize,
                      val_ty: I32ArrRegTy|
     -> Option<()> {
        let kind = match val_ty {
            I32ArrRegTy::Bool => LocalElemKind::Bool,
            I32ArrRegTy::I32 => LocalElemKind::I32,
            _ => return None,
        };
        match elem_kinds[slot] {
            LocalElemKind::Unknown => {
                elem_kinds[slot] = kind;
                Some(())
            }
            existing if existing == kind => Some(()),
            _ => None,
        }
    };

    while let Some(start_pc) = if let Some(pc) = wl_heap.pop() {
        Some(pc)
    } else if wl_len > 0 {
        wl_len -= 1;
        Some(wl_stack[wl_len])
    } else {
        None
    } {
        let slot = target_slot[start_pc] as usize;
        let base = slot * num_regs;
        state.copy_from_slice(&entry_states[base..base + num_regs]);
        let mut pc = start_pc;
        loop {
            if pc >= code_len {
                return None;
            }
            if pc > start_pc && target_slot[pc] != u32::MAX {
                merge_into(
                    pc,
                    state,
                    &target_slot,
                    &mut entry_states,
                    &mut state_init,
                    &mut wl_stack,
                    &mut wl_len,
                    &mut wl_heap,
                );
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { dst, .. } => {
                    set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?;
                }
                Instr::LoadConst { dst, idx } => match compiled.constants.get(idx as usize)? {
                    ConstValue::Int(_) => set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?,
                    ConstValue::Bool(_) => {
                        set_bool(state, &mut reg_uses_bool, &mut reg_written, dst)?
                    }
                    _ => return None,
                },
                Instr::LoadTrue { dst } | Instr::LoadFalse { dst } => {
                    set_bool(state, &mut reg_uses_bool, &mut reg_written, dst)?;
                }
                Instr::NewArray { dst, count: 0, .. } => {
                    let slot = new_array_pcs[..num_arrays]
                        .iter()
                        .position(|&arr_pc| arr_pc == pc)? as u8;
                    *state.get_mut(dst as usize)? = I32ArrRegTy::LocalArr(slot);
                    reg_written.set(dst as usize);
                }
                Instr::ToNumeric { dst, src } => {
                    if *state.get(src as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?;
                }
                Instr::Move { dst, src } => match *state.get(src as usize)? {
                    I32ArrRegTy::I32 => set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?,
                    I32ArrRegTy::Bool => {
                        set_bool(state, &mut reg_uses_bool, &mut reg_written, dst)?
                    }
                    I32ArrRegTy::LocalArr(slot) => {
                        *state.get_mut(dst as usize)? = I32ArrRegTy::LocalArr(slot);
                        reg_written.set(dst as usize);
                    }
                    I32ArrRegTy::Invalid => return None,
                },
                Instr::Add { dst, lhs, rhs }
                | Instr::Sub { dst, lhs, rhs }
                | Instr::Mul { dst, lhs, rhs }
                | Instr::Rem { dst, lhs, rhs }
                | Instr::BitAnd { dst, lhs, rhs }
                | Instr::BitOr { dst, lhs, rhs }
                | Instr::BitXor { dst, lhs, rhs }
                | Instr::Shl { dst, lhs, rhs }
                | Instr::Shr { dst, lhs, rhs } => {
                    if *state.get(lhs as usize)? != I32ArrRegTy::I32
                        || *state.get(rhs as usize)? != I32ArrRegTy::I32
                    {
                        return None;
                    }
                    set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?;
                }
                Instr::AddIntImm { dst, lhs, .. }
                | Instr::SubIntImm { dst, lhs, .. }
                | Instr::Neg { dst, src: lhs }
                | Instr::BitNot { dst, src: lhs } => {
                    if *state.get(lhs as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?;
                }
                Instr::Inc { reg } | Instr::Dec { reg } => {
                    if *state.get(reg as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    set_i32(state, &mut reg_uses_i32, &mut reg_written, reg)?;
                }
                Instr::Not { dst, src } => match *state.get(src as usize)? {
                    I32ArrRegTy::Bool | I32ArrRegTy::I32 => {
                        set_bool(state, &mut reg_uses_bool, &mut reg_written, dst)?;
                    }
                    _ => return None,
                },
                Instr::Lt { dst, lhs, rhs }
                | Instr::Le { dst, lhs, rhs }
                | Instr::Gt { dst, lhs, rhs }
                | Instr::Ge { dst, lhs, rhs } => {
                    if *state.get(lhs as usize)? != I32ArrRegTy::I32
                        || *state.get(rhs as usize)? != I32ArrRegTy::I32
                    {
                        return None;
                    }
                    set_bool(state, &mut reg_uses_bool, &mut reg_written, dst)?;
                }
                Instr::StrictEq { dst, lhs, rhs } | Instr::StrictNe { dst, lhs, rhs } => {
                    match (*state.get(lhs as usize)?, *state.get(rhs as usize)?) {
                        (I32ArrRegTy::I32, I32ArrRegTy::I32)
                        | (I32ArrRegTy::Bool, I32ArrRegTy::Bool) => {
                            set_bool(state, &mut reg_uses_bool, &mut reg_written, dst)?;
                        }
                        _ => return None,
                    }
                }
                Instr::GetProp { dst, obj, key, .. } => {
                    if compiled.strings.get(key as usize).map(String::as_str) != Some("length") {
                        return None;
                    }
                    let I32ArrRegTy::LocalArr(slot) = *state.get(obj as usize)? else {
                        return None;
                    };
                    obj_arr_slot[pc] = slot;
                    set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?;
                }
                Instr::CallMethod {
                    dst,
                    obj,
                    key,
                    args_start,
                    argc: 1,
                    ..
                } => {
                    if compiled.strings.get(key as usize).map(String::as_str) != Some("push") {
                        return None;
                    }
                    let I32ArrRegTy::LocalArr(slot) = *state.get(obj as usize)? else {
                        return None;
                    };
                    let val_ty = *state.get(args_start as usize)?;
                    unify_elem(&mut elem_kinds, slot as usize, val_ty)?;
                    obj_arr_slot[pc] = slot;
                    has_push = true;
                    set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?;
                }
                Instr::GetElem { dst, obj, key } => {
                    let I32ArrRegTy::LocalArr(slot) = *state.get(obj as usize)? else {
                        return None;
                    };
                    if *state.get(key as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    obj_arr_slot[pc] = slot;
                    match elem_kinds[slot as usize] {
                        LocalElemKind::Bool => {
                            set_bool(state, &mut reg_uses_bool, &mut reg_written, dst)?
                        }
                        LocalElemKind::I32 => {
                            set_i32(state, &mut reg_uses_i32, &mut reg_written, dst)?
                        }
                        LocalElemKind::Unknown => return None,
                    }
                }
                Instr::SetElem { obj, key, val } => {
                    let I32ArrRegTy::LocalArr(slot) = *state.get(obj as usize)? else {
                        return None;
                    };
                    if *state.get(key as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    let val_ty = *state.get(val as usize)?;
                    unify_elem(&mut elem_kinds, slot as usize, val_ty)?;
                    obj_arr_slot[pc] = slot;
                }
                // An `i32` key stays unchanged.
                Instr::ToElemKey { key, .. } => {
                    if *state.get(key as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                }
                Instr::Jump { target } => {
                    merge_into(
                        target as usize,
                        state,
                        &target_slot,
                        &mut entry_states,
                        &mut state_init,
                        &mut wl_stack,
                        &mut wl_len,
                        &mut wl_heap,
                    );
                    break;
                }
                Instr::JumpIfFalse { cond, target } | Instr::JumpIfTrue { cond, target } => {
                    if !matches!(
                        *state.get(cond as usize)?,
                        I32ArrRegTy::Bool | I32ArrRegTy::I32
                    ) {
                        return None;
                    }
                    merge_into(
                        target as usize,
                        state,
                        &target_slot,
                        &mut entry_states,
                        &mut state_init,
                        &mut wl_stack,
                        &mut wl_len,
                        &mut wl_heap,
                    );
                }
                Instr::LtJumpFalse { lhs, rhs, target }
                | Instr::LeJumpFalse { lhs, rhs, target } => {
                    if *state.get(lhs as usize)? != I32ArrRegTy::I32
                        || *state.get(rhs as usize)? != I32ArrRegTy::I32
                    {
                        return None;
                    }
                    merge_into(
                        target as usize,
                        state,
                        &target_slot,
                        &mut entry_states,
                        &mut state_init,
                        &mut wl_stack,
                        &mut wl_len,
                        &mut wl_heap,
                    );
                }
                Instr::LtIntImmJumpFalse { lhs, target, .. } => {
                    if *state.get(lhs as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    merge_into(
                        target as usize,
                        state,
                        &target_slot,
                        &mut entry_states,
                        &mut state_init,
                        &mut wl_stack,
                        &mut wl_len,
                        &mut wl_heap,
                    );
                }
                Instr::Return { val } => {
                    if *state.get(val as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    break;
                }
                Instr::Nop => {}
                _ => return None,
            }
            pc += 1;
        }
    }

    Some(I32ArrayPlan {
        target_slot,
        target_count,
        entry_states,
        state_init,
        reg_uses_i32,
        reg_uses_bool,
        reg_written,
        obj_arr_slot,
        elem_kinds,
        num_arrays,
        has_push,
        pc0_targeted,
        multi_return: return_count > 1,
    })
}

/// Returns `true` if `proto` is an `i32` + non-escaping local dense-array looping
/// function eligible for an unboxed native fast-path twin.
pub fn is_i32_array_eligible(
    module: &CompiledModule,
    proto_id: u32,
    proto: &FunctionProto,
) -> bool {
    is_native_eligible(module, proto)
        && !is_pure_int_body(proto_id, proto)
        && analyze_i32_array_body(module, proto_id, proto).is_some()
}

#[derive(Clone, Copy)]
enum CompileProfile {
    /// Full optimization (`opt_level = speed`, Ion register allocator).
    Speed,
    /// Skips mid-end e-graph optimization (`opt_level = none`) while keeping
    /// Ion register allocation for compact register usage across calls.
    NoOptIon,
    /// Fast compilation (`opt_level = none`, single-pass register allocator)
    /// for cold one-shot entry scripts, pure field-initializer constructors,
    /// thin twin wrappers, and non-escaping functions whose loops all combine
    /// string concatenation with a general runtime method call.
    Fast,
}

/// Returns the shared Cranelift flags of SJE code generation.
fn shared_flags(is_pic: bool, profile: CompileProfile) -> Result<settings::Flags, String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set(
            "opt_level",
            match profile {
                CompileProfile::Speed => "speed",
                CompileProfile::NoOptIon | CompileProfile::Fast => "none",
            },
        )
        .map_err(|e| e.to_string())?;
    if matches!(profile, CompileProfile::Fast) {
        flag_builder
            .set("regalloc_algorithm", "single_pass")
            .map_err(|e| e.to_string())?;
    }
    flag_builder
        .set("is_pic", if is_pic { "true" } else { "false" })
        .map_err(|e| e.to_string())?;
    flag_builder
        .set(
            "enable_verifier",
            if cfg!(debug_assertions) {
                "true"
            } else {
                "false"
            },
        )
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("unwind_info", "false")
        .map_err(|e| e.to_string())?;
    Ok(settings::Flags::new(flag_builder))
}

fn create_host_isa(is_pic: bool, profile: CompileProfile) -> Result<Arc<dyn TargetIsa>, String> {
    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    isa_builder
        .finish(shared_flags(is_pic, profile)?)
        .map_err(|e| e.to_string())
}

/// Builds a host-optimized Cranelift ISA with speed optimizations enabled.
///
/// The ISA enables the CPU features that the host supports, so the code may
/// not run on other machines of the same architecture. Use
/// [`build_target_isa`] for code that must run on other machines.
///
/// `cranelift-jit` only permits `is_pic = true` on `x86_64` (to use
/// GOT-relative loads beyond ±2 GiB) and requires `is_pic = false` on other
/// architectures such as `aarch64`. Relocatable object emission (`ObjectModule`)
/// uses `is_pic = true`.
pub fn build_host_isa(is_pic: bool) -> Result<Arc<dyn TargetIsa>, String> {
    static NON_PIC: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();
    static PIC: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();
    let cache = if is_pic { &PIC } else { &NON_PIC };
    cache
        .get_or_init(|| create_host_isa(is_pic, CompileProfile::Speed))
        .clone()
}

/// Builds a Cranelift ISA for `triple` with speed optimizations enabled.
///
/// The ISA enables only the baseline CPU features of the architecture, so the
/// code runs on every machine of the target. `x86_64` and `aarch64` targets
/// are supported. A target with an architecture other than the host
/// architecture needs the `cross-target` feature.
pub fn build_target_isa(triple: &Triple, is_pic: bool) -> Result<Arc<dyn TargetIsa>, String> {
    let isa_builder = isa::lookup(triple.clone()).map_err(|e| match e {
        isa::LookupError::SupportDisabled
            if matches!(
                triple.architecture,
                Architecture::X86_64 | Architecture::Aarch64(_)
            ) =>
        {
            format!(
                "code generation for `{triple}` needs the `cross-target` feature, because its architecture is not the host architecture"
            )
        }
        _ => format!("unsupported target `{triple}`: {e}"),
    })?;
    isa_builder
        .finish(shared_flags(is_pic, CompileProfile::Speed)?)
        .map_err(|e| e.to_string())
}

/// Builds a cached host ISA for a non-default compile profile.
fn build_profile_host_isa(
    is_pic: bool,
    profile: CompileProfile,
) -> Result<Arc<dyn TargetIsa>, String> {
    static FAST_NON_PIC: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();
    static FAST_PIC: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();
    static NOOPT_NON_PIC: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();
    static NOOPT_PIC: OnceLock<Result<Arc<dyn TargetIsa>, String>> = OnceLock::new();
    let cache = match (profile, is_pic) {
        (CompileProfile::Fast, false) => &FAST_NON_PIC,
        (CompileProfile::Fast, true) => &FAST_PIC,
        (CompileProfile::NoOptIon, false) => &NOOPT_NON_PIC,
        (CompileProfile::NoOptIon, true) => &NOOPT_PIC,
        (CompileProfile::Speed, _) => return build_host_isa(is_pic),
    };
    cache
        .get_or_init(|| create_host_isa(is_pic, profile))
        .clone()
}

fn isa_flag_values(isa: &dyn TargetIsa) -> Vec<(&'static str, String)> {
    isa.isa_flags()
        .iter()
        .map(|v| (v.name, v.value_string()))
        .collect()
}

/// Builds an ISA for `profile` with the same target and CPU features as `isa`.
fn isa_for_profile(
    isa: &dyn TargetIsa,
    profile: CompileProfile,
) -> Result<Arc<dyn TargetIsa>, String> {
    let is_pic = isa.flags().is_pic();
    let host = build_profile_host_isa(is_pic, profile)?;
    if build_host_isa(is_pic)
        .is_ok_and(|speed_host| core::ptr::addr_eq(Arc::as_ptr(&speed_host), isa))
    {
        return Ok(host);
    }
    if host.triple() == isa.triple() && isa_flag_values(host.as_ref()) == isa_flag_values(isa) {
        return Ok(host);
    }
    let mut isa_builder = isa::lookup(isa.triple().clone()).map_err(|e| e.to_string())?;
    for (name, value) in isa_flag_values(isa) {
        isa_builder.set(name, &value).map_err(|e| e.to_string())?;
    }
    isa_builder
        .finish(shared_flags(is_pic, profile)?)
        .map_err(|e| e.to_string())
}

/// Compiles `scratch.ctx` with the ISA for `profile` matching `cl_module`'s
/// target and emits its machine code into `cl_module`.
fn define_function_with_profile(
    cl_module: &mut dyn ClModule,
    func_id: ClFuncId,
    scratch: &mut CompilerScratch,
    cached_isa: &mut Option<Arc<dyn TargetIsa>>,
    profile: CompileProfile,
) -> Result<(), String> {
    let target_isa = match cached_isa {
        Some(isa) => isa,
        None => cached_isa.insert(isa_for_profile(cl_module.isa(), profile)?),
    };
    let mut ctrl_plane = ControlPlane::default();
    scratch
        .ctx
        .compile(target_isa.as_ref(), &mut ctrl_plane)
        .map_err(|e| format!("{:?}", e.inner))?;
    let compiled = scratch
        .ctx
        .compiled_code()
        .expect("compiled code after Context::compile");
    let alignment = compiled.buffer.min_alignment as u64;
    scratch.relocs.clear();
    scratch.relocs.extend(
        compiled
            .buffer
            .relocs()
            .iter()
            .map(|r| ModuleReloc::from_mach_reloc(r, &scratch.ctx.func, func_id)),
    );
    cl_module.define_function_bytes(func_id, alignment, compiled.code_buffer(), &scratch.relocs)
}

/// Conservative static value-kind lattice for bytecode registers in
/// [`lower_function`].
///
/// Every non-`Any` variant excludes `Symbol`, `BigInt`, and plain `Object`
/// (except `Array`, which is still an object for `ToPrimitive`/GC purposes, but
/// cannot carry `OBJECT_TAG`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum KnownVal {
    Uninit,
    ConstI32(i32),
    I32,
    Number,
    String,
    Array,
    /// `Bool`, `Null`, or `Undefined`.
    OtherPrim,
    /// Union of non-object, non-Symbol, non-BigInt primitives.
    Prim,
    Any,
}

impl KnownVal {
    #[inline]
    fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::Uninit, x) | (x, Self::Uninit) => x,
            (Self::Any, _) | (_, Self::Any) => Self::Any,
            (Self::ConstI32(_) | Self::I32, Self::ConstI32(_) | Self::I32) => Self::I32,
            (
                Self::ConstI32(_) | Self::I32 | Self::Number,
                Self::ConstI32(_) | Self::I32 | Self::Number,
            ) => Self::Number,
            (Self::Array, _) | (_, Self::Array) => Self::Any,
            _ => Self::Prim,
        }
    }

    #[inline]
    fn is_i32(self) -> bool {
        matches!(self, Self::ConstI32(_) | Self::I32)
    }

    #[inline]
    fn const_i32(self) -> Option<i32> {
        match self {
            Self::ConstI32(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    fn is_number(self) -> bool {
        matches!(self, Self::ConstI32(_) | Self::I32 | Self::Number)
    }

    #[inline]
    fn is_string(self) -> bool {
        matches!(self, Self::String)
    }

    #[inline]
    fn is_array(self) -> bool {
        matches!(self, Self::Array)
    }

    /// Guaranteed to be a primitive other than `Symbol` or `BigInt`:
    /// `ToPrimitive` is a no-op and cannot run JavaScript or trigger GC.
    #[inline]
    fn is_non_object_prim(self) -> bool {
        matches!(
            self,
            Self::ConstI32(_)
                | Self::I32
                | Self::Number
                | Self::String
                | Self::OtherPrim
                | Self::Prim
        )
    }

    /// Guaranteed not to carry `OBJECT_TAG` (includes `Array` as well as primitives).
    #[inline]
    fn is_non_object_tag(self) -> bool {
        self.is_non_object_prim() || self.is_array()
    }
}

/// Reusable scratch storage for forward [`KnownVal`] dataflow analysis.
#[derive(Default)]
struct KnownValScratch {
    pc_to_block: Vec<u32>,
    block_pcs: Vec<usize>,
    block_states: Vec<KnownVal>,
    cur: Vec<KnownVal>,
    num_regs: usize,
}

impl KnownValScratch {
    fn clear(&mut self) {
        self.pc_to_block.clear();
        self.block_pcs.clear();
        self.block_states.clear();
        self.cur.clear();
        self.num_regs = 0;
    }

    fn analyze(
        &mut self,
        proto: &FunctionProto,
        constants: &[ConstValue],
        pc_blocks: &[Option<Block>],
    ) {
        self.analyze_with_targets(proto, constants, |pc| {
            pc_blocks.get(pc).is_some_and(Option::is_some)
        });
    }

    fn analyze_with_targets(
        &mut self,
        proto: &FunctionProto,
        constants: &[ConstValue],
        is_block_start: impl Fn(usize) -> bool,
    ) {
        let code = &proto.code;
        let num_regs = proto.num_regs as usize;
        self.num_regs = num_regs;
        self.pc_to_block.clear();
        self.block_pcs.clear();
        self.block_states.clear();
        self.cur.clear();

        if code.is_empty() || num_regs == 0 {
            return;
        }

        self.pc_to_block.resize(code.len(), u32::MAX);
        for pc in 0..code.len() {
            if pc == 0 || is_block_start(pc) {
                self.pc_to_block[pc] = self.block_pcs.len() as u32;
                self.block_pcs.push(pc);
            }
        }

        let num_blocks = self.block_pcs.len();
        self.block_states
            .resize(num_blocks * num_regs, KnownVal::Uninit);
        self.cur.resize(num_regs, KnownVal::Any);

        let arity = (proto.arity as usize).min(num_regs);
        for v in &mut self.block_states[..arity] {
            *v = KnownVal::Any;
        }
        for v in &mut self.block_states[arity..num_regs] {
            *v = KnownVal::OtherPrim;
        }

        let mut changed = true;
        while changed {
            changed = false;
            for blk_idx in 0..num_blocks {
                let start = blk_idx * num_regs;
                if self.block_states[start] == KnownVal::Uninit {
                    continue;
                }
                self.cur
                    .copy_from_slice(&self.block_states[start..start + num_regs]);
                let start_pc = self.block_pcs[blk_idx];
                let mut pc = start_pc;
                while pc < code.len() {
                    if pc > start_pc && self.pc_to_block[pc] != u32::MAX {
                        let tgt_blk = self.pc_to_block[pc] as usize;
                        if join_block_state(&mut self.block_states, tgt_blk, num_regs, &self.cur) {
                            changed = true;
                        }
                        break;
                    }
                    let instr = code[pc];
                    transfer_known_val(instr, constants, &mut self.cur);
                    match instr {
                        Instr::Return { .. } | Instr::Throw { .. } => break,
                        Instr::Jump { target } => {
                            let t = target as usize;
                            if t < code.len() && self.pc_to_block[t] != u32::MAX {
                                let tgt_blk = self.pc_to_block[t] as usize;
                                if join_block_state(
                                    &mut self.block_states,
                                    tgt_blk,
                                    num_regs,
                                    &self.cur,
                                ) {
                                    changed = true;
                                }
                            }
                            break;
                        }
                        _ => {
                            if let Some(target) = instr_jump_target(instr) {
                                let t = target as usize;
                                if t < code.len() && self.pc_to_block[t] != u32::MAX {
                                    let tgt_blk = self.pc_to_block[t] as usize;
                                    if join_block_state(
                                        &mut self.block_states,
                                        tgt_blk,
                                        num_regs,
                                        &self.cur,
                                    ) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    pc += 1;
                }
            }
        }
    }

    #[inline]
    fn load_block_entry(&mut self, pc: usize) {
        if self.num_regs == 0 {
            return;
        }
        if let Some(&blk_idx) = self.pc_to_block.get(pc)
            && blk_idx != u32::MAX
        {
            let start = blk_idx as usize * self.num_regs;
            if self.block_states[start] == KnownVal::Uninit {
                self.cur.fill(KnownVal::Any);
            } else {
                self.cur
                    .copy_from_slice(&self.block_states[start..start + self.num_regs]);
            }
        }
    }

    #[inline]
    fn get(&self, reg: u16) -> KnownVal {
        self.cur.get(reg as usize).copied().unwrap_or(KnownVal::Any)
    }

    #[inline]
    fn step(&mut self, instr: Instr, constants: &[ConstValue]) {
        if self.num_regs != 0 {
            transfer_known_val(instr, constants, &mut self.cur);
        }
    }

    /// Returns `true` if `proto` contains at least one backward-jump loop and
    /// every backward-jump loop contains both a statically known string
    /// concatenation (`Add` or `AddIntImm` with a known string operand) and a
    /// general runtime method call (excluding single-argument `.push`, which
    /// lowers to the inline array-push fast path).
    ///
    /// Expects [`Self::analyze`] to have already run on `proto`.
    fn every_loop_has_string_concat_and_method_call(
        &mut self,
        compiled: &CompiledModule,
        proto: &FunctionProto,
    ) -> bool {
        if self.num_regs == 0 {
            return false;
        }
        let constants = &compiled.constants;
        let mut has_loop = false;
        let mut last_string_concat_pc: Option<usize> = None;
        let mut last_method_call_pc: Option<usize> = None;
        let mut reachable = true;
        for (pc, &instr) in proto.code.iter().enumerate() {
            if let Some(&blk_idx) = self.pc_to_block.get(pc)
                && blk_idx != u32::MAX
            {
                let start = blk_idx as usize * self.num_regs;
                if self.block_states[start] == KnownVal::Uninit {
                    reachable = false;
                } else {
                    reachable = true;
                    self.cur
                        .copy_from_slice(&self.block_states[start..start + self.num_regs]);
                }
            }
            if !reachable {
                continue;
            }
            match instr {
                Instr::Add { lhs, rhs, .. }
                    if self.get(lhs).is_string() || self.get(rhs).is_string() =>
                {
                    last_string_concat_pc = Some(pc);
                }
                Instr::AddIntImm { lhs, .. } if self.get(lhs).is_string() => {
                    last_string_concat_pc = Some(pc);
                }
                Instr::CallMethod { key, argc, .. }
                    if !(argc == 1
                        && compiled.strings.get(key as usize).map(String::as_str)
                            == Some("push")) =>
                {
                    last_method_call_pc = Some(pc);
                }
                _ => {}
            }
            if let Some(target) = instr_jump_target(instr)
                && (target as usize) <= pc
            {
                has_loop = true;
                if !last_string_concat_pc.is_some_and(|p| p >= target as usize)
                    || !last_method_call_pc.is_some_and(|p| p >= target as usize)
                {
                    return false;
                }
            }
            self.step(instr, constants);
            if matches!(
                instr,
                Instr::Return { .. } | Instr::Throw { .. } | Instr::Jump { .. }
            ) {
                reachable = false;
            }
        }
        has_loop
    }
}

#[inline]
fn join_block_state(
    block_states: &mut [KnownVal],
    blk_idx: usize,
    num_regs: usize,
    src: &[KnownVal],
) -> bool {
    let start = blk_idx * num_regs;
    let dst = &mut block_states[start..start + num_regs];
    let mut changed = false;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let next = d.join(s);
        if next != *d {
            *d = next;
            changed = true;
        }
    }
    changed
}

fn transfer_known_val(instr: Instr, constants: &[ConstValue], state: &mut [KnownVal]) {
    let set = |state: &mut [KnownVal], dst: u16, v: KnownVal| {
        if let Some(slot) = state.get_mut(dst as usize) {
            *slot = v;
        }
    };
    let get = |state: &[KnownVal], r: u16| state.get(r as usize).copied().unwrap_or(KnownVal::Any);

    match instr {
        Instr::LoadInt { dst, imm } => set(state, dst, KnownVal::ConstI32(imm)),
        Instr::LoadConst { dst, idx } => {
            let v = match constants.get(idx as usize) {
                Some(ConstValue::Int(i)) => KnownVal::ConstI32(*i),
                Some(ConstValue::Float(_)) => KnownVal::Number,
                Some(ConstValue::Bool(_) | ConstValue::Null | ConstValue::Undefined) => {
                    KnownVal::OtherPrim
                }
                Some(ConstValue::Str(_) | ConstValue::Utf16(_)) => KnownVal::String,
                _ => KnownVal::Any,
            };
            set(state, dst, v);
        }
        Instr::LoadUndef { dst }
        | Instr::LoadNull { dst }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst } => set(state, dst, KnownVal::OtherPrim),
        Instr::LoadThis { dst }
        | Instr::GetGlobal { dst, .. }
        | Instr::GetUpval { dst, .. }
        | Instr::NewObject { dst, .. }
        | Instr::GetProp { dst, .. }
        | Instr::GetElem { dst, .. }
        | Instr::ToPropKey { dst, .. }
        | Instr::MakeClosure { dst, .. }
        | Instr::DeleteElem { dst, .. }
        | Instr::CallKnown { dst, .. }
        | Instr::Call { dst, .. }
        | Instr::DirectEval { dst, .. }
        | Instr::CallMethod { dst, .. }
        | Instr::CallSpread { dst, .. }
        | Instr::Construct { dst, .. }
        | Instr::ConstructSpread { dst, .. } => set(state, dst, KnownVal::Any),
        // A primitive key stays unchanged; an object key becomes a primitive.
        Instr::ToElemKey { key, .. } => {
            if !get(state, key).is_non_object_prim() {
                set(state, key, KnownVal::Any);
            }
        }
        Instr::Move { dst, src } => {
            let v = get(state, src);
            set(state, dst, v);
        }
        Instr::NewArray { dst, .. } | Instr::ObjectKeys { dst, .. } => {
            set(state, dst, KnownVal::Array);
        }
        Instr::ToString { dst, .. } | Instr::TypeOf { dst, .. } => {
            set(state, dst, KnownVal::String);
        }
        Instr::Add { dst, lhs, rhs } => {
            let lk = get(state, lhs);
            let rk = get(state, rhs);
            let v = if lk.is_string() || rk.is_string() {
                KnownVal::String
            } else if lk.is_number() && rk.is_number() {
                KnownVal::Number
            } else {
                KnownVal::Any
            };
            set(state, dst, v);
        }
        Instr::AddIntImm { dst, lhs, .. } => {
            let lk = get(state, lhs);
            let v = if lk.is_string() {
                KnownVal::String
            } else if lk.is_number() {
                KnownVal::Number
            } else {
                KnownVal::Any
            };
            set(state, dst, v);
        }
        Instr::SubIntImm { dst, .. } | Instr::Ushr { dst, .. } => {
            set(state, dst, KnownVal::Number);
        }
        Instr::Sub { dst, lhs, rhs }
        | Instr::Mul { dst, lhs, rhs }
        | Instr::Div { dst, lhs, rhs }
        | Instr::Rem { dst, lhs, rhs }
        | Instr::Pow { dst, lhs, rhs } => {
            let v = if get(state, lhs).is_number() || get(state, rhs).is_number() {
                KnownVal::Number
            } else {
                KnownVal::Any
            };
            set(state, dst, v);
        }
        Instr::BitAnd { dst, lhs, rhs }
        | Instr::BitOr { dst, lhs, rhs }
        | Instr::BitXor { dst, lhs, rhs }
        | Instr::Shl { dst, lhs, rhs }
        | Instr::Shr { dst, lhs, rhs } => {
            let v = if get(state, lhs).is_number() || get(state, rhs).is_number() {
                KnownVal::I32
            } else {
                KnownVal::Any
            };
            set(state, dst, v);
        }
        Instr::Neg { dst, src } => {
            let v = if get(state, src).is_number() {
                KnownVal::Number
            } else {
                KnownVal::Any
            };
            set(state, dst, v);
        }
        Instr::BitNot { dst, src } => {
            let v = if get(state, src).is_number() {
                KnownVal::I32
            } else {
                KnownVal::Any
            };
            set(state, dst, v);
        }
        Instr::Inc { reg } | Instr::Dec { reg } => {
            let v = if get(state, reg).is_number() {
                KnownVal::Number
            } else {
                KnownVal::Any
            };
            set(state, reg, v);
        }
        Instr::ToNumber { dst, src } => {
            let sk = get(state, src);
            let v = if sk.is_number() { sk } else { KnownVal::Number };
            set(state, dst, v);
        }
        Instr::ToNumeric { dst, src } => {
            let sk = get(state, src);
            let v = if sk.is_number() { sk } else { KnownVal::Any };
            set(state, dst, v);
        }
        Instr::Not { dst, .. }
        | Instr::StrictEq { dst, .. }
        | Instr::StrictNe { dst, .. }
        | Instr::Eq { dst, .. }
        | Instr::Ne { dst, .. }
        | Instr::Lt { dst, .. }
        | Instr::Le { dst, .. }
        | Instr::Gt { dst, .. }
        | Instr::Ge { dst, .. }
        | Instr::In { dst, .. }
        | Instr::InstanceOf { dst, .. }
        | Instr::ForInHas { state: dst, .. } => set(state, dst, KnownVal::OtherPrim),
        Instr::SetGlobal { .. }
        | Instr::InitGlobal { .. }
        | Instr::SetUpval { .. }
        | Instr::Jump { .. }
        | Instr::JumpIfFalse { .. }
        | Instr::JumpIfTrue { .. }
        | Instr::JumpIfNullish { .. }
        | Instr::JumpIfNotNullish { .. }
        | Instr::LtJumpFalse { .. }
        | Instr::LeJumpFalse { .. }
        | Instr::LtIntImmJumpFalse { .. }
        | Instr::ArrayPush { .. }
        | Instr::ArraySpread { .. }
        | Instr::ObjectSpread { .. }
        | Instr::SetProp { .. }
        | Instr::SetElem { .. }
        | Instr::DefineOwnProp { .. }
        | Instr::DefineDataProp { .. }
        | Instr::SetProto { .. }
        | Instr::DefineAccessor { .. }
        | Instr::SetFunctionName { .. }
        | Instr::Return { .. }
        | Instr::Throw { .. }
        | Instr::CoerceThis
        | Instr::Nop => {}
        _ => state.fill(KnownVal::Any),
    }
}

/// Returns `true` if `instr` can invoke user JavaScript (and thus trigger GC)
/// given the static [`KnownVal`] state slice at the instruction.
#[inline]
fn instr_may_run_js_with_known_slice(instr: Instr, known: &[KnownVal]) -> bool {
    if !may_run_js(instr) {
        return false;
    }
    let get = |reg: u16| known.get(reg as usize).copied().unwrap_or(KnownVal::Any);
    match instr {
        Instr::Add { lhs, rhs, .. }
        | Instr::Sub { lhs, rhs, .. }
        | Instr::Mul { lhs, rhs, .. }
        | Instr::Div { lhs, rhs, .. }
        | Instr::Rem { lhs, rhs, .. }
        | Instr::Pow { lhs, rhs, .. }
        | Instr::BitAnd { lhs, rhs, .. }
        | Instr::BitOr { lhs, rhs, .. }
        | Instr::BitXor { lhs, rhs, .. }
        | Instr::Shl { lhs, rhs, .. }
        | Instr::Shr { lhs, rhs, .. }
        | Instr::Ushr { lhs, rhs, .. }
        | Instr::Eq { lhs, rhs, .. }
        | Instr::Ne { lhs, rhs, .. } => {
            !(get(lhs).is_non_object_prim() && get(rhs).is_non_object_prim())
        }
        Instr::ToElemKey { key, .. } => !get(key).is_non_object_prim(),
        Instr::AddIntImm { lhs: src, .. }
        | Instr::SubIntImm { lhs: src, .. }
        | Instr::Neg { src, .. }
        | Instr::BitNot { src, .. }
        | Instr::ToNumber { src, .. }
        | Instr::ToNumeric { src, .. }
        | Instr::ToString { src, .. } => !get(src).is_non_object_prim(),
        Instr::Inc { reg } | Instr::Dec { reg } => !get(reg).is_non_object_prim(),
        _ => true,
    }
}

/// Returns `true` if `instr` can invoke user JavaScript (and thus trigger GC)
/// given the static [`KnownVal`] state at the instruction.
#[inline]
fn instr_may_run_js_with_known(instr: Instr, known: &KnownValScratch) -> bool {
    instr_may_run_js_with_known_slice(instr, &known.cur)
}

/// Returns `true` if `instr` reads or writes bytecode register `reg`
/// (conservatively returns `true` for any instruction not explicitly listed).
fn instr_touches_reg(instr: Instr, reg: u16) -> bool {
    match instr {
        Instr::LoadConst { dst, .. }
        | Instr::LoadInt { dst, .. }
        | Instr::LoadUndef { dst }
        | Instr::LoadNull { dst }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst }
        | Instr::LoadThis { dst }
        | Instr::GetGlobal { dst, .. }
        | Instr::NewObject { dst, .. }
        | Instr::MakeClosure { dst, .. } => dst == reg,

        Instr::Move { dst, src }
        | Instr::Neg { dst, src }
        | Instr::BitNot { dst, src }
        | Instr::ToNumber { dst, src }
        | Instr::ToNumeric { dst, src }
        | Instr::ToString { dst, src }
        | Instr::Not { dst, src }
        | Instr::TypeOf { dst, src }
        | Instr::AddIntImm { dst, lhs: src, .. }
        | Instr::SubIntImm { dst, lhs: src, .. }
        | Instr::GetProp { dst, obj: src, .. }
        | Instr::ObjectKeys { dst, obj: src } => dst == reg || src == reg,

        Instr::SetGlobal { src, .. } | Instr::InitGlobal { src, .. } => src == reg,

        Instr::Add { dst, lhs, rhs }
        | Instr::Sub { dst, lhs, rhs }
        | Instr::Mul { dst, lhs, rhs }
        | Instr::Div { dst, lhs, rhs }
        | Instr::Rem { dst, lhs, rhs }
        | Instr::Pow { dst, lhs, rhs }
        | Instr::BitAnd { dst, lhs, rhs }
        | Instr::BitOr { dst, lhs, rhs }
        | Instr::BitXor { dst, lhs, rhs }
        | Instr::Shl { dst, lhs, rhs }
        | Instr::Shr { dst, lhs, rhs }
        | Instr::Ushr { dst, lhs, rhs }
        | Instr::StrictEq { dst, lhs, rhs }
        | Instr::StrictNe { dst, lhs, rhs }
        | Instr::Eq { dst, lhs, rhs }
        | Instr::Ne { dst, lhs, rhs }
        | Instr::Lt { dst, lhs, rhs }
        | Instr::Le { dst, lhs, rhs }
        | Instr::Gt { dst, lhs, rhs }
        | Instr::Ge { dst, lhs, rhs }
        | Instr::In { dst, lhs, rhs }
        | Instr::InstanceOf { dst, lhs, rhs }
        | Instr::GetElem {
            dst,
            obj: lhs,
            key: rhs,
        }
        | Instr::DeleteElem {
            dst,
            obj: lhs,
            key: rhs,
        } => dst == reg || lhs == reg || rhs == reg,

        Instr::ForInHas {
            state,
            obj,
            key,
            idx,
        } => state == reg || obj == reg || key == reg || idx == reg,

        Instr::Inc { reg: r } | Instr::Dec { reg: r } => r == reg,

        Instr::Nop | Instr::CoerceThis => false,

        Instr::ArrayPush { arr: a, val: b }
        | Instr::ArraySpread { arr: a, src: b }
        | Instr::ObjectSpread { obj: a, src: b }
        | Instr::SetProp { obj: a, val: b, .. }
        | Instr::DefineOwnProp { obj: a, val: b, .. }
        | Instr::SetProto { obj: a, proto: b }
        | Instr::ToElemKey { obj: a, key: b } => a == reg || b == reg,

        Instr::SetElem { obj, key, val } | Instr::DefineDataProp { obj, key, val } => {
            obj == reg || key == reg || val == reg
        }

        Instr::DefineAccessor { obj, key, func, .. }
        | Instr::DefineMethod { obj, key, func, .. } => obj == reg || key == reg || func == reg,

        Instr::NewArray { dst, start, count } => {
            dst == reg || (reg >= start && reg < start.saturating_add(count))
        }

        _ => true,
    }
}

/// Deferred state for a `NewObject` fused with 1..=4 distinct `DefineOwnProp`
/// instructions in the same straight-line basic block.
struct ActiveFusedObj {
    obj_reg: u16,
    count: u8,
    next_idx: u8,
    def_pcs: [usize; 4],
    keys: [u32; 4],
    vals: [Value; 4],
}

/// Scans ahead from `Instr::NewObject { dst: obj_reg, cap }` (`1 <= cap <= 4`)
/// within the same basic block to collect up to 4 distinct `DefineOwnProp`
/// instructions whose intervening code cannot reference `obj_reg`, branch, run
/// JS, or trigger GC.
#[allow(clippy::too_many_arguments)]
fn scan_fused_object_literal(
    code: &[Instr],
    start_pc: usize,
    obj_reg: u16,
    pc_blocks: &[Option<Block>],
    compiled: &CompiledModule,
    known: &KnownValScratch,
    scan_known: &mut Vec<KnownVal>,
    undef_val: Value,
) -> Option<ActiveFusedObj> {
    scan_known.clear();
    scan_known.extend_from_slice(&known.cur);
    if !scan_known.is_empty() {
        transfer_known_val(code[start_pc], &compiled.constants, scan_known);
    }

    let mut def_pcs = [0usize; 4];
    let mut keys = [0u32; 4];
    let mut count = 0usize;

    let mut scan_pc = start_pc + 1;
    while scan_pc < code.len() && count < 4 {
        if pc_blocks[scan_pc].is_some() {
            break;
        }
        let instr = code[scan_pc];
        if let Instr::DefineOwnProp { obj, key, val } = instr
            && obj == obj_reg
        {
            if val == obj_reg {
                break;
            }
            let Some(key_str) = compiled.strings.get(key as usize).map(String::as_str) else {
                break;
            };
            let dup = (0..count).any(|i| {
                keys[i] == key
                    || compiled.strings.get(keys[i] as usize).map(String::as_str) == Some(key_str)
            });
            if dup {
                break;
            }
            def_pcs[count] = scan_pc;
            keys[count] = key;
            count += 1;
            scan_pc += 1;
            continue;
        }
        if instr_jump_target(instr).is_some()
            || matches!(
                instr,
                Instr::Return { .. } | Instr::Throw { .. } | Instr::ObjectSpread { .. }
            )
            || instr_touches_reg(instr, obj_reg)
            || instr_may_run_js_with_known_slice(instr, scan_known)
        {
            break;
        }
        if !scan_known.is_empty() {
            transfer_known_val(instr, &compiled.constants, scan_known);
        }
        scan_pc += 1;
    }

    if count == 0 {
        return None;
    }
    Some(ActiveFusedObj {
        obj_reg,
        count: count as u8,
        next_idx: 0,
        def_pcs,
        keys,
        vals: [undef_val; 4],
    })
}

fn emit_fused_new_object(
    b: &mut FunctionBuilder<'_>,
    refs: &mut FuncRefs<'_>,
    ctx_val: Value,
    fused: &ActiveFusedObj,
) -> Result<Value, String> {
    let pack_keys = |k0: u32, k1: u32| -> i64 { (u64::from(k0) | (u64::from(k1) << 32)) as i64 };
    let call = match fused.count {
        1 => {
            let h = refs.helper(b.func, Helper::NewObjectLit1)?;
            let k0 = b.ins().iconst(types::I32, i64::from(fused.keys[0]));
            b.ins().call(h, &[ctx_val, k0, fused.vals[0]])
        }
        2 => {
            let h = refs.helper(b.func, Helper::NewObjectLit2)?;
            let k01 = b
                .ins()
                .iconst(types::I64, pack_keys(fused.keys[0], fused.keys[1]));
            b.ins()
                .call(h, &[ctx_val, k01, fused.vals[0], fused.vals[1]])
        }
        3 => {
            let h = refs.helper(b.func, Helper::NewObjectLit3)?;
            let k01 = b
                .ins()
                .iconst(types::I64, pack_keys(fused.keys[0], fused.keys[1]));
            let k2 = b.ins().iconst(types::I32, i64::from(fused.keys[2]));
            b.ins().call(
                h,
                &[
                    ctx_val,
                    k01,
                    k2,
                    fused.vals[0],
                    fused.vals[1],
                    fused.vals[2],
                ],
            )
        }
        4 => {
            let h = refs.helper(b.func, Helper::NewObjectLit4)?;
            let k01 = b
                .ins()
                .iconst(types::I64, pack_keys(fused.keys[0], fused.keys[1]));
            let k23 = b
                .ins()
                .iconst(types::I64, pack_keys(fused.keys[2], fused.keys[3]));
            b.ins().call(
                h,
                &[
                    ctx_val,
                    k01,
                    k23,
                    fused.vals[0],
                    fused.vals[1],
                    fused.vals[2],
                    fused.vals[3],
                ],
            )
        }
        _ => unreachable!("fused object literal count is in 1..=4"),
    };
    Ok(b.inst_results(call)[0])
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum Helper {
    Add,
    AddStr,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Neg,
    BitNot,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ushr,
    Inc,
    Dec,
    ToNumber,
    ToNumeric,
    ToString,
    ToBoolean,
    TypeOf,
    StrictEq,
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    InstanceOf,
    GetGlobal,
    SetGlobal,
    InitGlobal,
    NewObject,
    NewObjectLit1,
    NewObjectLit2,
    NewObjectLit3,
    NewObjectLit4,
    NewArray,
    ArrayPush,
    ArrayPushOne,
    LocalBufGrow,
    LocalBufFill,
    LocalBufFree,
    ArrayPushIntact,
    ArraySpread,
    ObjectSpread,
    GetProp,
    SetProp,
    GetElem,
    SetElem,
    DefineOwnProp,
    DefineDataProp,
    DeleteElem,
    ObjectKeys,
    ForInHas,
    SetProto,
    DefineAccessor,
    ToPropKey,
    ToElemKey,
    SetFunctionName,
    MakeClosure,
    Call,
    Call0,
    CallMethod,
    CallMethod1,
    CallKnown,
    CallSpread,
    Construct,
    ConstructSpread,
    Construct1,
    Construct2,
    Throw,
    GcSafepoint,
    DirectEval,
    CoerceThis,
    DeclareGlobals,
    CallKnownByName,
    KnownBound,
}

const HELPER_COUNT: usize = Helper::KnownBound as usize + 1;

/// Object-safe bridge over [`cranelift_module::Module`] so codegen lowering
/// compiles once instead of monomorphizing separately for `JITModule` and
/// `ObjectModule`.
trait ClModule {
    fn isa(&self) -> &dyn TargetIsa;
    fn target_config(&self) -> TargetFrontendConfig;
    fn make_signature(&self) -> Signature;
    fn clear_signature(&self, sig: &mut Signature);
    fn clear_context(&self, ctx: &mut Context);
    fn declare_function(
        &mut self,
        name: &str,
        linkage: Linkage,
        signature: &Signature,
    ) -> Result<ClFuncId, String>;
    fn declare_anonymous_function(&mut self, signature: &Signature) -> Result<ClFuncId, String>;
    fn declare_func_in_func(&mut self, func_id: ClFuncId, func: &mut Function) -> FuncRef;
    fn define_function(&mut self, func_id: ClFuncId, ctx: &mut Context) -> Result<(), String>;
    fn define_function_bytes(
        &mut self,
        func_id: ClFuncId,
        alignment: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
    ) -> Result<(), String>;
}

struct ModuleBridge<'a, M>(&'a mut M);

impl<M: Module> ClModule for ModuleBridge<'_, M> {
    fn isa(&self) -> &dyn TargetIsa {
        Module::isa(self.0)
    }

    fn target_config(&self) -> TargetFrontendConfig {
        Module::target_config(self.0)
    }

    fn make_signature(&self) -> Signature {
        Module::make_signature(self.0)
    }

    fn clear_signature(&self, sig: &mut Signature) {
        Module::clear_signature(self.0, sig);
    }

    fn clear_context(&self, ctx: &mut Context) {
        Module::clear_context(self.0, ctx);
    }

    fn declare_function(
        &mut self,
        name: &str,
        linkage: Linkage,
        signature: &Signature,
    ) -> Result<ClFuncId, String> {
        Module::declare_function(self.0, name, linkage, signature).map_err(|e| e.to_string())
    }

    fn declare_anonymous_function(&mut self, signature: &Signature) -> Result<ClFuncId, String> {
        Module::declare_anonymous_function(self.0, signature).map_err(|e| e.to_string())
    }

    fn declare_func_in_func(&mut self, func_id: ClFuncId, func: &mut Function) -> FuncRef {
        Module::declare_func_in_func(self.0, func_id, func)
    }

    fn define_function(&mut self, func_id: ClFuncId, ctx: &mut Context) -> Result<(), String> {
        Module::define_function(self.0, func_id, ctx).map_err(|e| format!("{e:?}"))
    }

    fn define_function_bytes(
        &mut self,
        func_id: ClFuncId,
        alignment: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
    ) -> Result<(), String> {
        Module::define_function_bytes(self.0, func_id, alignment, bytes, relocs)
            .map_err(|e| e.to_string())
    }
}

/// Lazily declares runtime helper imports in a Cranelift module on first use.
struct HelperTable {
    ids: [Option<ClFuncId>; HELPER_COUNT],
    ptr_ty: types::Type,
    sig: Signature,
}

impl HelperTable {
    fn new(module: &dyn ClModule, ptr_ty: types::Type) -> Self {
        Self {
            ids: [None; HELPER_COUNT],
            ptr_ty,
            sig: module.make_signature(),
        }
    }

    fn get_or_declare(
        &mut self,
        module: &mut dyn ClModule,
        helper: Helper,
    ) -> Result<ClFuncId, String> {
        let idx = helper as usize;
        if let Some(id) = self.ids[idx] {
            return Ok(id);
        }

        let ptr_ty = self.ptr_ty;
        let i64t = types::I64;
        let i32t = types::I32;

        let (name, params, ret): (&str, &[types::Type], Option<types::Type>) = match helper {
            Helper::Add => ("sje_rt_add", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::AddStr => ("sje_rt_add_str", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Sub => ("sje_rt_sub", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Mul => ("sje_rt_mul", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Div => ("sje_rt_div", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Rem => ("sje_rt_rem", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Pow => ("sje_rt_pow", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Neg => ("sje_rt_neg", &[ptr_ty, i64t], Some(i64t)),
            Helper::BitNot => ("sje_rt_bit_not", &[ptr_ty, i64t], Some(i64t)),
            Helper::BitAnd => ("sje_rt_bit_and", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::BitOr => ("sje_rt_bit_or", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::BitXor => ("sje_rt_bit_xor", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Shl => ("sje_rt_shl", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Shr => ("sje_rt_shr", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Ushr => ("sje_rt_ushr", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Inc => ("sje_rt_inc", &[ptr_ty, i64t], Some(i64t)),
            Helper::Dec => ("sje_rt_dec", &[ptr_ty, i64t], Some(i64t)),
            Helper::ToNumber => ("sje_rt_to_number", &[ptr_ty, i64t], Some(i64t)),
            Helper::ToNumeric => ("sje_rt_to_numeric", &[ptr_ty, i64t], Some(i64t)),
            Helper::ToString => ("sje_rt_to_string", &[ptr_ty, i64t], Some(i64t)),
            Helper::ToBoolean => ("sje_rt_to_boolean", &[ptr_ty, i64t], Some(i64t)),
            Helper::TypeOf => ("sje_rt_typeof", &[ptr_ty, i64t], Some(i64t)),
            Helper::StrictEq => ("sje_rt_strict_eq", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Eq => ("sje_rt_eq", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Gt => ("sje_rt_gt", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Ge => ("sje_rt_ge", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Lt => ("sje_rt_lt", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Le => ("sje_rt_le", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::In => ("sje_rt_in", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::InstanceOf => ("sje_rt_instanceof", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::GetGlobal => ("sje_rt_get_global", &[ptr_ty, i32t], Some(i64t)),
            Helper::CoerceThis => ("sje_rt_coerce_this", &[ptr_ty, i64t], Some(i64t)),
            Helper::DeclareGlobals => ("sje_rt_declare_globals", &[ptr_ty, i32t], Some(i64t)),
            Helper::SetGlobal => ("sje_rt_set_global", &[ptr_ty, i32t, i64t, i32t], Some(i64t)),
            Helper::InitGlobal => (
                "sje_rt_init_global",
                &[ptr_ty, i32t, i64t, i32t],
                Some(i64t),
            ),
            Helper::NewObject => ("sje_rt_new_object", &[ptr_ty, i32t], Some(i64t)),
            Helper::NewObjectLit1 => ("sje_rt_new_object_lit_1", &[ptr_ty, i32t, i64t], Some(i64t)),
            Helper::NewObjectLit2 => (
                "sje_rt_new_object_lit_2",
                &[ptr_ty, i64t, i64t, i64t],
                Some(i64t),
            ),
            Helper::NewObjectLit3 => (
                "sje_rt_new_object_lit_3",
                &[ptr_ty, i64t, i32t, i64t, i64t, i64t],
                Some(i64t),
            ),
            Helper::NewObjectLit4 => (
                "sje_rt_new_object_lit_4",
                &[ptr_ty, i64t, i64t, i64t, i64t, i64t, i64t],
                Some(i64t),
            ),
            Helper::NewArray => ("sje_rt_new_array", &[ptr_ty, ptr_ty, i32t], Some(i64t)),
            Helper::ArrayPush => ("sje_rt_array_push", &[ptr_ty, i64t, i64t], None),
            Helper::ArrayPushOne => ("sje_rt_array_push_one", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::LocalBufGrow => ("sje_rt_local_buf_grow", &[ptr_ty, i32t], Some(i64t)),
            Helper::LocalBufFill => (
                "sje_rt_local_buf_fill",
                &[ptr_ty, ptr_ty, i64t, i32t, i32t],
                Some(i64t),
            ),
            Helper::LocalBufFree => ("sje_rt_local_buf_free", &[ptr_ty, ptr_ty, i32t], None),
            Helper::ArrayPushIntact => ("sje_rt_array_push_intact", &[ptr_ty], Some(i32t)),
            Helper::ArraySpread => ("sje_rt_array_spread", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::ObjectSpread => ("sje_rt_object_spread", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::GetProp => (
                "sje_rt_get_prop",
                &[ptr_ty, i64t, i32t, i32t, i32t],
                Some(i64t),
            ),
            Helper::SetProp => (
                "sje_rt_set_prop",
                &[ptr_ty, i64t, i32t, i64t, i32t, i32t],
                Some(i64t),
            ),
            Helper::GetElem => ("sje_rt_get_elem", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::SetElem => (
                "sje_rt_set_elem",
                &[ptr_ty, i64t, i64t, i64t, i32t],
                Some(i64t),
            ),
            Helper::DefineOwnProp => (
                "sje_rt_define_own_prop",
                &[ptr_ty, i64t, i32t, i64t],
                Some(i64t),
            ),
            Helper::DefineDataProp => (
                "sje_rt_define_data_prop",
                &[ptr_ty, i64t, i64t, i64t],
                Some(i64t),
            ),
            Helper::DeleteElem => (
                "sje_rt_delete_elem",
                &[ptr_ty, i64t, i64t, i32t],
                Some(i64t),
            ),
            Helper::ObjectKeys => ("sje_rt_object_keys", &[ptr_ty, i64t], Some(i64t)),
            Helper::ForInHas => (
                "sje_rt_for_in_has",
                &[ptr_ty, i64t, i64t, i64t, i64t],
                Some(i64t),
            ),
            Helper::SetProto => ("sje_rt_set_proto", &[ptr_ty, i64t, i64t], None),
            Helper::ToPropKey => ("sje_rt_to_prop_key", &[ptr_ty, i64t], Some(i64t)),
            Helper::ToElemKey => ("sje_rt_to_elem_key", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::SetFunctionName => (
                "sje_rt_set_function_name",
                &[ptr_ty, i64t, i64t, i32t],
                None,
            ),
            Helper::DefineAccessor => (
                "sje_rt_define_accessor",
                &[ptr_ty, i64t, i64t, i64t, i32t],
                None,
            ),
            Helper::MakeClosure => ("sje_rt_make_closure", &[ptr_ty, i32t, i64t], Some(i64t)),
            Helper::Call => ("sje_rt_call", &[ptr_ty, i64t, ptr_ty, i32t], Some(i64t)),
            Helper::Call0 => ("sje_rt_call_0", &[ptr_ty, i64t], Some(i64t)),
            Helper::CallMethod => (
                "sje_rt_call_method",
                &[ptr_ty, i64t, i32t, ptr_ty, i32t, i32t, i32t],
                Some(i64t),
            ),
            Helper::CallMethod1 => (
                "sje_rt_call_method_1",
                &[ptr_ty, i64t, i32t, i64t, i64t],
                Some(i64t),
            ),
            Helper::CallKnown => (
                "sje_rt_call_known",
                &[ptr_ty, i32t, ptr_ty, i32t],
                Some(i64t),
            ),
            Helper::CallKnownByName => (
                "sje_rt_call_known_by_name",
                &[ptr_ty, i32t, ptr_ty, i32t],
                Some(i64t),
            ),
            Helper::KnownBound => ("sje_rt_known_bound", &[ptr_ty, i32t], Some(i32t)),
            Helper::CallSpread => (
                "sje_rt_call_spread",
                &[ptr_ty, i64t, i64t, i64t],
                Some(i64t),
            ),
            Helper::ConstructSpread => {
                ("sje_rt_construct_spread", &[ptr_ty, i64t, i64t], Some(i64t))
            }
            Helper::Construct => (
                "sje_rt_construct",
                &[ptr_ty, i64t, ptr_ty, i32t],
                Some(i64t),
            ),
            Helper::Construct1 => ("sje_rt_construct_1", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Construct2 => (
                "sje_rt_construct_2",
                &[ptr_ty, i64t, i64t, i64t],
                Some(i64t),
            ),
            Helper::Throw => ("sje_rt_throw", &[ptr_ty, i64t], Some(i64t)),
            Helper::GcSafepoint => ("sje_rt_gc_safepoint", &[ptr_ty], None),
            Helper::DirectEval => (
                "sje_rt_direct_eval",
                &[ptr_ty, i64t, ptr_ty, i32t, i32t, i64t],
                Some(i64t),
            ),
        };

        module.clear_signature(&mut self.sig);
        for &p in params {
            self.sig.params.push(AbiParam::new(p));
        }
        if let Some(r) = ret {
            self.sig.returns.push(AbiParam::new(r));
        }
        let id = module.declare_function(name, Linkage::Import, &self.sig)?;
        self.ids[idx] = Some(id);
        Ok(id)
    }
}

/// A self-recursive integer twin takes a trailing depth argument. Array
/// twins and non-recursive integer twins keep their original signature.
#[derive(Clone, Copy)]
struct I32Twin {
    id: ClFuncId,
    recursive: bool,
    /// The twin appends to a local array as `Array.prototype.push` would, so its
    /// callers must first check that `push` is still the intrinsic function.
    guard_push: bool,
}

impl I32Twin {
    fn call(self, b: &mut FunctionBuilder<'_>, callee: FuncRef, args: &[Value]) -> Value {
        let call = if self.recursive {
            let depth = b.ins().iconst(types::I32, i64::from(MAX_I32_DEPTH));
            let mut params = [depth; MAX_DIRECT_ARITY as usize + 1];
            params[..args.len()].copy_from_slice(args);
            b.ins().call(callee, &params[..=args.len()])
        } else {
            b.ins().call(callee, args)
        };
        b.inst_results(call)[0]
    }
}

/// Unboxed twin callable directly from a single-site `Instr::CallKnown` when
/// its NaN-boxed wrapper is skipped.
#[derive(Clone, Copy)]
enum DirectTwin {
    /// A negative result requests deoptimization.
    I32(I32Twin),
    /// `fn(f64...) -> f64` (pure-`f64` twin); never deopts once all args are numeric.
    F64(ClFuncId),
}

/// Per-function lazy cache of Cranelift [`FuncRef`] imports for runtime helpers
/// and direct native callees.
struct FuncRefs<'a> {
    helpers: &'a mut HelperTable,
    fn_ids: &'a [Option<ClFuncId>],
    cl_module: &'a mut dyn ClModule,
    helper_refs: [Option<FuncRef>; HELPER_COUNT],
    direct_refs: &'a mut Vec<Option<FuncRef>>,
}

impl<'a> FuncRefs<'a> {
    fn new(
        helpers: &'a mut HelperTable,
        fn_ids: &'a [Option<ClFuncId>],
        cl_module: &'a mut dyn ClModule,
        direct_refs: &'a mut Vec<Option<FuncRef>>,
    ) -> Self {
        direct_refs.clear();
        Self {
            helpers,
            fn_ids,
            cl_module,
            helper_refs: [None; HELPER_COUNT],
            direct_refs,
        }
    }

    #[inline]
    fn helper(&mut self, func: &mut Function, helper: Helper) -> Result<FuncRef, String> {
        let idx = helper as usize;
        if let Some(fref) = self.helper_refs[idx] {
            return Ok(fref);
        }
        let cl_id = self.helpers.get_or_declare(self.cl_module, helper)?;
        let fref = self.cl_module.declare_func_in_func(cl_id, func);
        self.helper_refs[idx] = Some(fref);
        Ok(fref)
    }

    #[inline]
    fn direct(&mut self, func: &mut Function, proto_id: usize) -> Option<FuncRef> {
        let cl_id = self.fn_ids[proto_id]?;
        if self.direct_refs.is_empty() {
            self.direct_refs.resize(self.fn_ids.len(), None);
        }
        if let Some(fref) = self.direct_refs[proto_id] {
            return Some(fref);
        }
        let fref = self.cl_module.declare_func_in_func(cl_id, func);
        self.direct_refs[proto_id] = Some(fref);
        Some(fref)
    }

    #[inline]
    fn direct_twin(&mut self, func: &mut Function, proto_id: usize, cl_id: ClFuncId) -> FuncRef {
        debug_assert!(self.fn_ids[proto_id].is_none());
        if self.direct_refs.is_empty() {
            self.direct_refs.resize(self.fn_ids.len(), None);
        }
        if let Some(fref) = self.direct_refs[proto_id] {
            return fref;
        }
        let fref = self.cl_module.declare_func_in_func(cl_id, func);
        self.direct_refs[proto_id] = Some(fref);
        fref
    }
}

/// Reusable scratch storage for computing exact natural-loop PC membership.
#[derive(Default)]
struct LoopMembershipScratch {
    in_loop: Vec<bool>,
    pred_head: Vec<u32>,
    pred_edges: Vec<u32>,
    worklist: Vec<u32>,
    visited: Vec<u32>,
}

impl LoopMembershipScratch {
    fn clear(&mut self) {
        self.in_loop.clear();
        self.pred_head.clear();
        self.pred_edges.clear();
        self.worklist.clear();
        self.visited.clear();
    }

    fn mark_backedge(&mut self, src: usize, target: usize, generation: &mut u32) {
        *generation = generation.wrapping_add(1);
        if *generation == 0 {
            self.visited.fill(0);
            *generation = 1;
        }
        let stamp = *generation;
        self.in_loop[target] = true;
        self.visited[target] = stamp;
        if self.visited[src] != stamp {
            self.visited[src] = stamp;
            self.in_loop[src] = true;
            self.worklist.push(src as u32);
        }
        while let Some(u) = self.worklist.pop() {
            let start = self.pred_head[u as usize] as usize;
            let end = self.pred_head[u as usize + 1] as usize;
            for &p in &self.pred_edges[start..end] {
                let p_idx = p as usize;
                if self.visited[p_idx] != stamp {
                    self.visited[p_idx] = stamp;
                    self.in_loop[p_idx] = true;
                    self.worklist.push(p);
                }
            }
        }
    }

    /// Computes exact natural-loop membership for every PC in `proto.code`.
    ///
    /// For every backward CFG edge `src -> target` (`target <= src`), marks
    /// `target` and every PC that can reach `src` without passing through
    /// `target`. Respects all jump/branch opcodes, fallthrough edges, and
    /// exception/return handler edges.
    fn compute(&mut self, proto: &FunctionProto) -> &[bool] {
        let code = &proto.code;
        let code_len = code.len();
        self.in_loop.clear();
        self.in_loop.resize(code_len, false);
        if code_len == 0 {
            return &self.in_loop;
        }

        // Count incoming CFG edges for each PC in `pred_head[1..=code_len]`.
        self.pred_head.clear();
        self.pred_head.resize(code_len + 1, 0);

        let mut has_backedge = false;
        for (pc, &instr) in code.iter().enumerate() {
            if let Some(t) = instr_jump_target(instr) {
                let t = t as usize;
                if t < code_len {
                    self.pred_head[t + 1] += 1;
                    if t <= pc {
                        has_backedge = true;
                    }
                }
            }
            if instr_falls_through(instr) && pc + 1 < code_len {
                self.pred_head[pc + 2] += 1;
            }
        }
        for handler in &proto.handlers {
            let target = handler.catch_pc as usize;
            if target < code_len {
                let start = (handler.try_start as usize).min(code_len);
                let end = (handler.try_end as usize).min(code_len);
                if start < end {
                    self.pred_head[target + 1] += (end - start) as u32;
                    if target < end {
                        has_backedge = true;
                    }
                }
            }
        }
        for handler in &proto.return_handlers {
            let target = handler.handler_pc as usize;
            if target < code_len {
                let start = (handler.try_start as usize).min(code_len);
                let end = (handler.try_end as usize).min(code_len);
                if start < end {
                    self.pred_head[target + 1] += (end - start) as u32;
                    if target < end {
                        has_backedge = true;
                    }
                }
            }
        }

        if !has_backedge {
            return &self.in_loop;
        }

        for i in 1..=code_len {
            self.pred_head[i] += self.pred_head[i - 1];
        }
        let total_edges = self.pred_head[code_len] as usize;
        self.pred_edges.clear();
        self.pred_edges.resize(total_edges, 0);

        // Reuse `self.visited` as temporary per-PC write cursor into `pred_edges`.
        self.visited.clear();
        self.visited.extend_from_slice(&self.pred_head[..code_len]);

        for (pc, &instr) in code.iter().enumerate() {
            if let Some(t) = instr_jump_target(instr) {
                let t = t as usize;
                if t < code_len {
                    let slot = self.visited[t] as usize;
                    self.pred_edges[slot] = pc as u32;
                    self.visited[t] = (slot + 1) as u32;
                }
            }
            if instr_falls_through(instr) && pc + 1 < code_len {
                let next = pc + 1;
                let slot = self.visited[next] as usize;
                self.pred_edges[slot] = pc as u32;
                self.visited[next] = (slot + 1) as u32;
            }
        }
        for handler in &proto.handlers {
            let target = handler.catch_pc as usize;
            if target < code_len {
                let start = (handler.try_start as usize).min(code_len);
                let end = (handler.try_end as usize).min(code_len);
                for pc in start..end {
                    let slot = self.visited[target] as usize;
                    self.pred_edges[slot] = pc as u32;
                    self.visited[target] = (slot + 1) as u32;
                }
            }
        }
        for handler in &proto.return_handlers {
            let target = handler.handler_pc as usize;
            if target < code_len {
                let start = (handler.try_start as usize).min(code_len);
                let end = (handler.try_end as usize).min(code_len);
                for pc in start..end {
                    let slot = self.visited[target] as usize;
                    self.pred_edges[slot] = pc as u32;
                    self.visited[target] = (slot + 1) as u32;
                }
            }
        }

        self.visited.fill(0);
        self.worklist.clear();
        let mut generation: u32 = 0;

        for (pc, &instr) in code.iter().enumerate() {
            if let Some(t) = instr_jump_target(instr) {
                let t = t as usize;
                if t < code_len && t <= pc {
                    self.mark_backedge(pc, t, &mut generation);
                }
            }
        }
        for handler in &proto.handlers {
            let target = handler.catch_pc as usize;
            if target < code_len {
                let start = (handler.try_start as usize).min(code_len);
                let end = (handler.try_end as usize).min(code_len);
                for pc in start..end {
                    if target <= pc {
                        self.mark_backedge(pc, target, &mut generation);
                    }
                }
            }
        }
        for handler in &proto.return_handlers {
            let target = handler.handler_pc as usize;
            if target < code_len {
                let start = (handler.try_start as usize).min(code_len);
                let end = (handler.try_end as usize).min(code_len);
                for pc in start..end {
                    if target <= pc {
                        self.mark_backedge(pc, target, &mut generation);
                    }
                }
            }
        }

        &self.in_loop
    }
}

/// Computes exact natural-loop membership for every PC in `proto.code`.
#[cfg(all(test, feature = "jit"))]
pub(crate) fn compute_in_loop_pcs(proto: &FunctionProto) -> Vec<bool> {
    let mut scratch = LoopMembershipScratch::default();
    scratch.compute(proto).to_vec()
}

/// Identifies functions that may execute more than once: escaped closures,
/// functions called from looping callers, functions with more than one
/// `CallKnown` call site, recursive functions (direct or mutual), and any
/// function transitively called by such a function.
///
/// Functions returning `false` execute at most once per program run, so
/// non-loop setup/teardown instructions inside them can use compact cold
/// helper calls instead of inline fast paths.
pub(crate) fn compute_called_in_loop_or_escaped(compiled: &CompiledModule) -> Vec<bool> {
    let n = compiled.functions.len();
    let mut hot = vec![false; n];
    if n <= 1 {
        return hot;
    }

    let mut unique_caller = vec![u32::MAX; n];
    let mut hoisted_global = vec![u32::MAX; n];
    let mut global_read = vec![false; compiled.strings.len()];
    let mut has_dynamic_global = false;

    for (caller_id, proto) in compiled.functions.iter().enumerate() {
        let mut first_backedge_target = usize::MAX;
        for (pc, &instr) in proto.code.iter().enumerate() {
            if let Some(t) = instr_jump_target(instr) {
                let t = t as usize;
                if t <= pc {
                    first_backedge_target = first_backedge_target.min(t);
                }
            }
        }
        let caller_has_loop = first_backedge_target != usize::MAX;

        // Track the contiguous hoisted declaration prologue at the start of
        // `functions[0]`: optional `LoadUndef` at PC 0 and `DeclareGlobals` followed by
        // `(MakeClosure { dst, proto_id }, SetGlobal { name, src: dst })` pairs.
        let mut in_hoisted_prologue = caller_id == 0;
        let mut expect_hoisted_set_global_pc = usize::MAX;

        for (pc, &instr) in proto.code.iter().enumerate() {
            if in_hoisted_prologue {
                if pc == expect_hoisted_set_global_pc {
                    expect_hoisted_set_global_pc = usize::MAX;
                    continue;
                }
                if pc == 0 && matches!(instr, Instr::LoadUndef { .. })
                    || matches!(instr, Instr::DeclareGlobals { .. })
                {
                    continue;
                }
            }
            match instr {
                Instr::MakeClosure { dst, proto_id } => {
                    let pid = proto_id as usize;
                    if pid >= n {
                        in_hoisted_prologue = false;
                        continue;
                    }
                    if in_hoisted_prologue
                        && pc < first_backedge_target
                        && hoisted_global[pid] == u32::MAX
                        && let Some(&Instr::SetGlobal { name, src }) = proto.code.get(pc + 1)
                        && src == dst
                    {
                        hoisted_global[pid] = name;
                        expect_hoisted_set_global_pc = pc + 1;
                    } else {
                        in_hoisted_prologue = false;
                        hot[pid] = true;
                    }
                }
                Instr::GetGlobal { name, .. }
                | Instr::GetGlobalOrUndef { name, .. }
                | Instr::ResolveWith { name, .. } => {
                    in_hoisted_prologue = false;
                    let idx = name as usize;
                    if idx < global_read.len() {
                        global_read[idx] = true;
                        if compiled.strings[idx] == "globalThis" {
                            has_dynamic_global = true;
                        }
                    }
                }
                Instr::DirectEval { .. } | Instr::EnterWith { .. } => {
                    in_hoisted_prologue = false;
                    has_dynamic_global = true;
                }
                Instr::LoadThis { .. } if caller_id == 0 => {
                    in_hoisted_prologue = false;
                    has_dynamic_global = true;
                }
                Instr::CallKnown { proto_id, .. } => {
                    in_hoisted_prologue = false;
                    let callee = proto_id as usize;
                    if callee >= n {
                        continue;
                    }
                    if callee == caller_id
                        || callee == 0
                        || caller_has_loop
                        || unique_caller[callee] != u32::MAX
                    {
                        hot[callee] = true;
                    } else {
                        unique_caller[callee] = caller_id as u32;
                    }
                }
                _ => {
                    in_hoisted_prologue = false;
                }
            }
        }
    }

    for pid in 0..n {
        let gname = hoisted_global[pid];
        if gname != u32::MAX
            && (has_dynamic_global || global_read.get(gname as usize).copied().unwrap_or(true))
        {
            hot[pid] = true;
        }
    }

    // Propagate hotness transitively through `unique_caller` chains (and mark
    // any mutual-recursion cycle hot). State: 0 = unvisited, 1 = visiting, 2 = done.
    let mut state = vec![0u8; n];
    let mut stack = Vec::new();
    for start in 0..n {
        if state[start] != 0 {
            continue;
        }
        stack.clear();
        let mut cur = start;
        let result_hot = loop {
            if hot[cur] {
                break true;
            }
            if state[cur] == 2 {
                break false;
            }
            if state[cur] == 1 {
                break true;
            }
            state[cur] = 1;
            stack.push(cur);
            let caller = unique_caller[cur];
            if caller == u32::MAX {
                break false;
            }
            cur = caller as usize;
        };
        for &node in &stack {
            hot[node] = result_hot;
            state[node] = 2;
        }
    }

    hot
}

/// Returns `true` if `proto` needs the per-function IC table pointer loaded in
/// its prologue (i.e. has at least one hot `GetProp`/`SetProp` that will emit
/// an inline IC fast path).
pub(crate) fn function_has_hot_prop_ic(
    compiled: &CompiledModule,
    proto: &FunctionProto,
    cold_fallback: bool,
    has_loop: bool,
    in_loop: &[bool],
) -> bool {
    if cold_fallback || proto.ic_count == 0 {
        return false;
    }
    let use_loop_cold_sites = !in_loop.is_empty();
    proto.code.iter().enumerate().any(|(pc, &instr)| {
        if use_loop_cold_sites && !in_loop[pc] {
            return false;
        }
        match instr {
            Instr::GetProp { key, .. } => {
                !(has_loop
                    && compiled.strings.get(key as usize).map(String::as_str) == Some("length"))
            }
            Instr::SetProp { .. } => true,
            _ => false,
        }
    })
}

/// Reusable per-thread Cranelift and lowering scratch buffers.
struct CompilerScratch {
    ctx: Context,
    fb_ctx: FunctionBuilderContext,
    liveness: LivenessScratch,
    known_vals: KnownValScratch,
    loop_membership: LoopMembershipScratch,
    fused_obj_known: Vec<KnownVal>,
    pc_blocks: Vec<Option<Block>>,
    vars: Vec<Variable>,
    root_values: Vec<Value>,
    direct_refs: Vec<Option<FuncRef>>,
    relocs: Vec<ModuleReloc>,
    i32_live_in: Vec<u64>,
    i32_target_slot: Vec<u32>,
    i32_has_backedge: Vec<bool>,
    i32_entry_consts: Vec<EntryConst>,
    i32_block_bounds: Vec<I32Range>,
    i32_block_init: Vec<bool>,
    i32_cur_bounds: Vec<I32Range>,
    i32_taken_bounds: Vec<I32Range>,
    i32_inline: PureI32BodyScratch,
    i32_array: I32ArrayScratch,
}

impl CompilerScratch {
    #[cold]
    #[inline(never)]
    fn new() -> Box<Self> {
        Box::new(Self {
            ctx: Context::new(),
            fb_ctx: FunctionBuilderContext::new(),
            liveness: LivenessScratch::default(),
            known_vals: KnownValScratch::default(),
            loop_membership: LoopMembershipScratch::default(),
            fused_obj_known: Vec::new(),
            pc_blocks: Vec::new(),
            vars: Vec::new(),
            root_values: Vec::new(),
            direct_refs: Vec::new(),
            relocs: Vec::new(),
            i32_live_in: Vec::new(),
            i32_target_slot: Vec::new(),
            i32_has_backedge: Vec::new(),
            i32_entry_consts: Vec::new(),
            i32_block_bounds: Vec::new(),
            i32_block_init: Vec::new(),
            i32_cur_bounds: Vec::new(),
            i32_taken_bounds: Vec::new(),
            i32_inline: PureI32BodyScratch::default(),
            i32_array: I32ArrayScratch::default(),
        })
    }
}

thread_local! {
    static COMPILER_SCRATCH: RefCell<Option<Box<CompilerScratch>>> = const { RefCell::new(None) };
}

/// RAII checkout guard for [`COMPILER_SCRATCH`].
///
/// Takes the thread-local scratch buffers on entry (or allocates fresh ones
/// when absent or re-entrant) and returns them cleanly on drop. If lowering
/// returned early before [`FunctionBuilder::finalize`], `fb_ctx` is replaced
/// with an empty instance; if unwinding from a panic, the buffers are dropped
/// so the thread-local stays empty and unpoisoned.
struct CompilerScratchGuard {
    scratch: Option<Box<CompilerScratch>>,
    fb_ctx_clean: bool,
}

impl CompilerScratchGuard {
    fn take() -> Self {
        let scratch = COMPILER_SCRATCH
            .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut slot| slot.take()))
            .ok()
            .flatten()
            .unwrap_or_else(CompilerScratch::new);
        Self {
            scratch: Some(scratch),
            fb_ctx_clean: true,
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut CompilerScratch {
        self.scratch
            .as_deref_mut()
            .expect("CompilerScratchGuard is live until drop")
    }
}

impl Drop for CompilerScratchGuard {
    fn drop(&mut self) {
        let Some(mut scratch) = self.scratch.take() else {
            return;
        };
        if std::thread::panicking() {
            return;
        }
        scratch.ctx.clear();
        if !self.fb_ctx_clean {
            scratch.fb_ctx = FunctionBuilderContext::new();
        }
        scratch.pc_blocks.clear();
        scratch.vars.clear();
        scratch.root_values.clear();
        scratch.direct_refs.clear();
        scratch.relocs.clear();
        scratch.known_vals.clear();
        scratch.loop_membership.clear();
        scratch.i32_live_in.clear();
        scratch.i32_target_slot.clear();
        scratch.i32_has_backedge.clear();
        scratch.i32_entry_consts.clear();
        scratch.i32_block_bounds.clear();
        scratch.i32_block_init.clear();
        scratch.i32_cur_bounds.clear();
        scratch.i32_taken_bounds.clear();
        scratch.i32_array.clear();
        let _ = COMPILER_SCRATCH.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut()
                && slot.is_none()
            {
                *slot = Some(scratch);
            }
        });
    }
}

/// Result of compiling all eligible functions of a [`CompiledModule`] into a
/// Cranelift [`Module`].
pub(crate) struct CompiledCranelift {
    /// Standard NaN-boxed function IDs indexed by `proto_id`.
    /// `None` for non-eligible functions and for twin-only functions whose
    /// NaN-boxed wrapper was skipped.
    pub fn_ids: Vec<Option<ClFuncId>>,
    /// Whether `proto_id` was compiled to native code (either as a standard
    /// NaN-boxed function in `fn_ids` or as an unboxed twin).
    pub has_native: Vec<bool>,
}

/// Compiles all eligible functions of `compiled` into the Cranelift `Module`
/// (either a `JITModule` or an `ObjectModule`). Returns `Vec<Option<ClFuncId>>`
/// indexed by `proto_id`.
pub fn compile_to_cranelift<M: Module>(
    compiled: &CompiledModule,
    cl_module: &mut M,
) -> Result<Vec<Option<ClFuncId>>, String> {
    compile_to_cranelift_module(compiled, cl_module).map(|res| res.fn_ids)
}

pub(crate) fn compile_to_cranelift_module<M: Module>(
    compiled: &CompiledModule,
    cl_module: &mut M,
) -> Result<CompiledCranelift, String> {
    compile_to_cranelift_inner(compiled, &mut ModuleBridge(cl_module))
}

fn compile_to_cranelift_inner(
    compiled: &CompiledModule,
    cl_module: &mut dyn ClModule,
) -> Result<CompiledCranelift, String> {
    let ptr_ty = cl_module.target_config().pointer_type();
    let mut helpers = HelperTable::new(cl_module, ptr_ty);
    let mut fast_isa = None;
    let mut noopt_ion_isa = None;

    // Pass 1a: Classify native-eligible functions and unboxed twin plans.
    let n = compiled.functions.len();
    let mut eligible = vec![false; n];
    let mut has_native = vec![false; n];
    let mut is_pure_i32 = vec![false; n];
    let mut wrapper_only_twin = vec![false; n];
    let mut f64_plans: Vec<Option<PureF64Plan>> = (0..n).map(|_| None).collect();
    let mut i32_array_plans: Vec<Option<I32ArrayPlan>> = Vec::new();
    let mut any_eligible = false;
    let mut any_wrapper_only_twin = false;

    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        if !is_native_eligible(compiled, proto)
            || (proto_id == 0
                && (!proto.upvalues.is_empty()
                    || estimate_native_frame_bytes(proto) > sje_aot_rt::MAX_NATIVE_STACK_BYTES))
        {
            continue;
        }
        any_eligible = true;
        eligible[proto_id] = true;
        has_native[proto_id] = true;

        if is_pure_int_body(proto_id as u32, proto) {
            is_pure_i32[proto_id] = true;
            if has_loop_or_self_call(proto_id as u32, proto) {
                wrapper_only_twin[proto_id] = true;
                any_wrapper_only_twin = true;
            }
        } else if let Some(plan) = analyze_pure_f64_body(compiled, proto_id as u32, proto) {
            f64_plans[proto_id] = Some(plan);
            wrapper_only_twin[proto_id] = true;
            any_wrapper_only_twin = true;
        } else if let Some(plan) = analyze_i32_array_body(compiled, proto_id as u32, proto) {
            if i32_array_plans.is_empty() {
                i32_array_plans.resize_with(n, || None);
            }
            i32_array_plans[proto_id] = Some(plan);
            wrapper_only_twin[proto_id] = true;
            any_wrapper_only_twin = true;
        }
    }

    if !any_eligible {
        return Ok(CompiledCranelift {
            fn_ids: vec![None; n],
            has_native,
        });
    }

    let direct_budgets = crate::dispatch_budget::plan_direct_call_budgets(compiled, &has_native);

    // Pass 1b: Count direct-callable, arity-matching `CallKnown` sites
    // targeting wrapper-only twins from functions lowered by `lower_function`.
    // Wrapper-only twins always have `proto_id != 0`, no upvalues, and a loop
    // or self-recursion, so `plan_native_fns` never exports them in
    // `native_fns`. Targets rejected by `direct_budgets` (such as unbounded recursive or
    // oversized call trees) must stay on the VM stack and are never called
    // directly. When at most one direct-callable site calls a wrapper-only
    // twin, skip declaring/compiling its NaN-boxed wrapper and emit the direct
    // twin call inline at that single site when `direct_budgets` allows it.
    let mut twin_call_sites = vec![0u32; n];
    if any_wrapper_only_twin {
        for (caller_id, proto) in compiled.functions.iter().enumerate() {
            if !eligible[caller_id] || wrapper_only_twin[caller_id] {
                continue;
            }
            for &instr in &proto.code {
                if let Instr::CallKnown {
                    proto_id: target,
                    argc,
                    ..
                } = instr
                {
                    let tid = target as usize;
                    if tid < n
                        && wrapper_only_twin[tid]
                        && direct_budgets[tid].is_some()
                        && argc == compiled.functions[tid].arity
                    {
                        twin_call_sites[tid] = twin_call_sites[tid].saturating_add(1);
                    }
                }
            }
        }
    }

    // Pass 1c: Declare every needed NaN-boxed function AND unboxed twin.
    let mut fn_ids: Vec<Option<ClFuncId>> = vec![None; n];
    let mut i32_twins: Vec<Option<I32Twin>> = vec![None; n];
    let mut f64_twins: Vec<Option<(ClFuncId, PureF64Plan)>> = (0..n).map(|_| None).collect();
    let mut i32_array_twins: Vec<Option<(ClFuncId, I32ArrayPlan)>> = Vec::new();
    let mut direct_twins: Vec<Option<DirectTwin>> = vec![None; n];
    let mut sig = cl_module.make_signature();

    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        if !eligible[proto_id] {
            continue;
        }
        let skip_wrapper = wrapper_only_twin[proto_id] && twin_call_sites[proto_id] <= 1;
        let allow_direct_twin = skip_wrapper && direct_budgets[proto_id].is_some();
        debug_assert!(!skip_wrapper || (proto_id != 0 && proto.upvalues.is_empty()));

        if !skip_wrapper {
            cl_module.clear_signature(&mut sig);
            sig.params.push(AbiParam::new(ptr_ty)); // ctx
            sig.params.push(AbiParam::new(types::I64)); // this_val
            for _ in 0..proto.arity {
                sig.params.push(AbiParam::new(types::I64));
            }
            if !proto.upvalues.is_empty() {
                sig.params.push(AbiParam::new(ptr_ty)); // upvals_ptr
            }
            sig.returns.push(AbiParam::new(types::I64));

            let fid = if proto_id == 0 {
                cl_module.declare_function("sje_fn_0", Linkage::Export, &sig)?
            } else {
                cl_module.declare_anonymous_function(&sig)?
            };
            fn_ids[proto_id] = Some(fid);
        }

        if is_pure_i32[proto_id] {
            cl_module.clear_signature(&mut sig);
            let recursive = pure_i32_has_self_call(proto);
            for _ in 0..proto.arity + u16::from(recursive) {
                sig.params.push(AbiParam::new(types::I32));
            }
            sig.returns.push(AbiParam::new(types::I64));
            let ifid = cl_module.declare_anonymous_function(&sig)?;
            let twin = I32Twin {
                id: ifid,
                recursive,
                guard_push: false,
            };
            i32_twins[proto_id] = Some(twin);
            if allow_direct_twin {
                direct_twins[proto_id] = Some(DirectTwin::I32(twin));
            }
        } else if let Some(plan) = f64_plans[proto_id].take() {
            cl_module.clear_signature(&mut sig);
            for _ in 0..proto.arity {
                sig.params.push(AbiParam::new(types::F64));
            }
            sig.returns.push(AbiParam::new(types::F64));
            let ffid = cl_module.declare_anonymous_function(&sig)?;
            f64_twins[proto_id] = Some((ffid, plan));
            if allow_direct_twin {
                direct_twins[proto_id] = Some(DirectTwin::F64(ffid));
            }
        } else if let Some(plan) = i32_array_plans.get_mut(proto_id).and_then(Option::take) {
            cl_module.clear_signature(&mut sig);
            for _ in 0..proto.arity {
                sig.params.push(AbiParam::new(types::I32));
            }
            sig.returns.push(AbiParam::new(types::I64));
            let has_push = plan.has_push;
            let afid = cl_module
                .declare_anonymous_function(&sig)
                .map_err(|e| e.to_string())?;
            if i32_array_twins.is_empty() {
                i32_array_twins.resize_with(n, || None);
            }
            i32_array_twins[proto_id] = Some((afid, plan));
            if allow_direct_twin {
                direct_twins[proto_id] = Some(DirectTwin::I32(I32Twin {
                    id: afid,
                    recursive: false,
                    guard_push: has_push,
                }));
            }
        }
    }

    let direct_ids: Vec<Option<ClFuncId>> = direct_budgets
        .iter()
        .zip(&fn_ids)
        .map(|(budget, id)| budget.and(*id))
        .collect();
    let mut guard = CompilerScratchGuard::take();

    // Pass 2a: Define unboxed `i32` twin functions.
    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        let Some(twin) = i32_twins[proto_id] else {
            continue;
        };
        let cl_ifid = twin.id;
        guard.fb_ctx_clean = false;
        let use_fast_compile = {
            let scratch = guard.get_mut();
            cl_module.clear_context(&mut scratch.ctx);
            for _ in 0..proto.arity + u16::from(twin.recursive) {
                scratch
                    .ctx
                    .func
                    .signature
                    .params
                    .push(AbiParam::new(types::I32));
            }
            scratch
                .ctx
                .func
                .signature
                .returns
                .push(AbiParam::new(types::I64));

            lower_pure_i32_function(proto, cl_ifid, cl_module, scratch)
        };
        guard.fb_ctx_clean = true;
        if use_fast_compile {
            define_function_with_profile(
                cl_module,
                cl_ifid,
                guard.get_mut(),
                &mut noopt_ion_isa,
                CompileProfile::NoOptIon,
            )
            .map_err(|e| format!("Cranelift i32 codegen failed for fn {proto_id}: {e}"))?;
        } else {
            cl_module
                .define_function(cl_ifid, &mut guard.get_mut().ctx)
                .map_err(|e| format!("Cranelift i32 codegen failed for fn {proto_id}: {e}"))?;
        }
    }

    // Pass 2b: Define unboxed `f64` twin functions.
    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        let Some((cl_ffid, ref plan)) = f64_twins[proto_id] else {
            continue;
        };
        guard.fb_ctx_clean = false;
        {
            let scratch = guard.get_mut();
            cl_module.clear_context(&mut scratch.ctx);
            for _ in 0..proto.arity {
                scratch
                    .ctx
                    .func
                    .signature
                    .params
                    .push(AbiParam::new(types::F64));
            }
            scratch
                .ctx
                .func
                .signature
                .returns
                .push(AbiParam::new(types::F64));

            lower_pure_f64_function(
                compiled,
                proto,
                plan,
                cl_module,
                &mut scratch.ctx,
                &mut scratch.fb_ctx,
            );
        }
        guard.fb_ctx_clean = true;
        cl_module
            .define_function(cl_ffid, &mut guard.get_mut().ctx)
            .map_err(|e| format!("Cranelift f64 codegen failed for fn {proto_id}: {e}"))?;
    }

    // Pass 2c: Define unboxed `i32` + local dense-array twin functions.
    if !i32_array_twins.is_empty() {
        for (proto_id, proto) in compiled.functions.iter().enumerate() {
            let Some((cl_afid, ref plan)) = i32_array_twins[proto_id] else {
                continue;
            };
            guard.fb_ctx_clean = false;
            {
                let scratch = guard.get_mut();
                cl_module.clear_context(&mut scratch.ctx);
                for _ in 0..proto.arity {
                    scratch
                        .ctx
                        .func
                        .signature
                        .params
                        .push(AbiParam::new(types::I32));
                }
                scratch
                    .ctx
                    .func
                    .signature
                    .returns
                    .push(AbiParam::new(types::I64));

                lower_i32_array_function(
                    compiled,
                    proto,
                    plan,
                    &mut helpers,
                    cl_module,
                    scratch,
                    ptr_ty,
                )?;
            }
            guard.fb_ctx_clean = true;
            define_function_with_profile(
                cl_module,
                cl_afid,
                guard.get_mut(),
                &mut noopt_ion_isa,
                CompileProfile::NoOptIon,
            )
            .map_err(|e| format!("Cranelift i32-array codegen failed for fn {proto_id}: {e}"))?;
        }
    }

    // Pass 2d: Define standard NaN-boxed functions (with fast prologue to twin if present).
    let called_in_loop_or_escaped = compute_called_in_loop_or_escaped(compiled);
    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        let Some(cl_fid) = fn_ids[proto_id] else {
            continue;
        };
        guard.fb_ctx_clean = false;
        let profile = {
            let scratch = guard.get_mut();
            cl_module.clear_context(&mut scratch.ctx);
            scratch
                .ctx
                .func
                .signature
                .params
                .push(AbiParam::new(ptr_ty));
            scratch
                .ctx
                .func
                .signature
                .params
                .push(AbiParam::new(types::I64));
            for _ in 0..proto.arity {
                scratch
                    .ctx
                    .func
                    .signature
                    .params
                    .push(AbiParam::new(types::I64));
            }
            if !proto.upvalues.is_empty() {
                scratch
                    .ctx
                    .func
                    .signature
                    .params
                    .push(AbiParam::new(ptr_ty));
            }
            scratch
                .ctx
                .func
                .signature
                .returns
                .push(AbiParam::new(types::I64));

            let has_loop = has_backward_jump(proto);
            let one_shot_entry = proto_id == 0 && !has_loop;
            if let Some(twin) = i32_twins[proto_id]
                && has_loop_or_self_call(proto_id as u32, proto)
            {
                lower_pure_i32_wrapper(
                    proto_id as u32,
                    proto,
                    twin,
                    &mut helpers,
                    cl_module,
                    &mut scratch.ctx,
                    &mut scratch.fb_ctx,
                    ptr_ty,
                )?;
                CompileProfile::Fast
            } else if let Some((cl_ffid, _)) = f64_twins[proto_id] {
                lower_pure_f64_wrapper(
                    proto_id as u32,
                    proto,
                    cl_ffid,
                    &mut helpers,
                    cl_module,
                    &mut scratch.ctx,
                    &mut scratch.fb_ctx,
                    ptr_ty,
                )?;
                CompileProfile::Fast
            } else if let Some((cl_afid, plan)) =
                i32_array_twins.get(proto_id).and_then(Option::as_ref)
            {
                lower_pure_i32_wrapper(
                    proto_id as u32,
                    proto,
                    I32Twin {
                        id: *cl_afid,
                        recursive: false,
                        guard_push: plan.has_push,
                    },
                    &mut helpers,
                    cl_module,
                    &mut scratch.ctx,
                    &mut scratch.fb_ctx,
                    ptr_ty,
                )?;
                CompileProfile::Fast
            } else {
                let cold_fallback = one_shot_entry || is_pure_ctor_proto(compiled, proto);
                lower_function(
                    compiled,
                    proto_id as u32,
                    proto,
                    &direct_ids,
                    &direct_twins,
                    direct_budgets[proto_id].is_some_and(|budget| budget.poll_calls()),
                    i32_twins[proto_id].map(|t| t.id),
                    cold_fallback,
                    called_in_loop_or_escaped[proto_id],
                    &mut helpers,
                    cl_module,
                    scratch,
                    ptr_ty,
                )?;
                if cold_fallback
                    || should_use_fast_string_loop(
                        compiled,
                        proto,
                        called_in_loop_or_escaped[proto_id],
                        has_loop,
                        &mut scratch.known_vals,
                    )
                {
                    CompileProfile::Fast
                } else if should_use_noopt_ion(compiled, proto) {
                    CompileProfile::NoOptIon
                } else {
                    CompileProfile::Speed
                }
            }
        };
        guard.fb_ctx_clean = true;

        match profile {
            CompileProfile::Fast => {
                define_function_with_profile(
                    cl_module,
                    cl_fid,
                    guard.get_mut(),
                    &mut fast_isa,
                    CompileProfile::Fast,
                )
                .map_err(|e| format!("Cranelift codegen failed for fn {proto_id}: {e}"))?;
            }
            CompileProfile::NoOptIon => {
                define_function_with_profile(
                    cl_module,
                    cl_fid,
                    guard.get_mut(),
                    &mut noopt_ion_isa,
                    CompileProfile::NoOptIon,
                )
                .map_err(|e| format!("Cranelift codegen failed for fn {proto_id}: {e}"))?;
            }
            CompileProfile::Speed => {
                cl_module
                    .define_function(cl_fid, &mut guard.get_mut().ctx)
                    .map_err(|e| format!("Cranelift codegen failed for fn {proto_id}: {e}"))?;
            }
        }
    }

    Ok(CompiledCranelift { fn_ids, has_native })
}

/// Inclusive signed 32-bit integer range (`min <= max` always holds).
#[derive(Clone, Copy, PartialEq, Eq)]
struct I32Range {
    min: i32,
    max: i32,
}

impl I32Range {
    const TOP: Self = Self {
        min: i32::MIN,
        max: i32::MAX,
    };

    #[inline]
    const fn constant(v: i32) -> Self {
        Self { min: v, max: v }
    }

    #[inline]
    const fn as_const(self) -> Option<i32> {
        if self.min == self.max {
            Some(self.min)
        } else {
            None
        }
    }

    #[inline]
    fn join(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    fn max_abs(self) -> u64 {
        u64::from(self.min.unsigned_abs().max(self.max.unsigned_abs()))
    }
}

#[derive(Clone, Copy)]
enum EntryConst {
    None,
    Const { load_pc: usize, imm: i32 },
    Invalid,
}

/// Maximum product magnitude (`2^52 < 2^53`) where IEEE-754 `f64`
/// multiplication is guaranteed exact, so `ToInt32((a as f64) * (b as f64))`
/// equals `a.wrapping_mul(b)` for all `i32` operands within the proven ranges.
const MAX_EXACT_F64_MUL_ABS: u64 = 1u64 << 52;

/// Computes, for each PC in a pure-`i32` function, the bitset of registers
/// that may be read in a non-bitwise context before being overwritten or
/// leaving the function.
///
/// If a register is absent from `live_in[pc + 1]`, any value written to it at
/// `pc` is either dead or only consumed by `ToInt32`/`ToUint32`-mod-32 bitwise
/// operations, so exact-in-`f64` arithmetic may wrap without overflow deopt.
fn compute_non_bitwise_live_in(code: &[Instr], num_regs: usize, live_in: &mut Vec<u64>) {
    live_in.clear();
    if num_regs > 64 {
        return;
    }
    let len = code.len();
    live_in.resize(len, 0);
    loop {
        let mut changed = false;
        for pc in (0..len).rev() {
            let instr = code[pc];
            let next_live = if pc + 1 < len { live_in[pc + 1] } else { 0 };
            let live_after = match instr {
                Instr::Return { .. } => 0,
                Instr::Jump { target } => live_in.get(target as usize).copied().unwrap_or(0),
                Instr::LtJumpFalse { target, .. }
                | Instr::LeJumpFalse { target, .. }
                | Instr::LtIntImmJumpFalse { target, .. } => {
                    next_live | live_in.get(target as usize).copied().unwrap_or(0)
                }
                _ => next_live,
            };

            let mut new_in = live_after;
            // Clear the overwritten destination register before recording reads.
            match instr {
                Instr::LoadInt { dst, .. }
                | Instr::Move { dst, .. }
                | Instr::ToNumeric { dst, .. }
                | Instr::Add { dst, .. }
                | Instr::AddIntImm { dst, .. }
                | Instr::Sub { dst, .. }
                | Instr::SubIntImm { dst, .. }
                | Instr::Mul { dst, .. }
                | Instr::BitAnd { dst, .. }
                | Instr::BitOr { dst, .. }
                | Instr::BitXor { dst, .. }
                | Instr::Shl { dst, .. }
                | Instr::Shr { dst, .. }
                | Instr::BitNot { dst, .. }
                | Instr::Neg { dst, .. }
                | Instr::CallKnown { dst, .. } => {
                    new_in &= !(1u64 << dst);
                }
                Instr::Inc { reg } | Instr::Dec { reg } => {
                    new_in &= !(1u64 << reg);
                }
                Instr::Jump { .. }
                | Instr::LtJumpFalse { .. }
                | Instr::LeJumpFalse { .. }
                | Instr::LtIntImmJumpFalse { .. }
                | Instr::Return { .. }
                | Instr::Nop => {}
                _ => unreachable!("excluded by is_pure_int_eligible"),
            }

            // Record every register read outside `ToInt32` bitwise operations.
            match instr {
                Instr::Move { src, .. }
                | Instr::ToNumeric { src, .. }
                | Instr::AddIntImm { lhs: src, .. }
                | Instr::SubIntImm { lhs: src, .. }
                | Instr::Neg { src, .. }
                | Instr::LtIntImmJumpFalse { lhs: src, .. }
                | Instr::Return { val: src } => {
                    new_in |= 1u64 << src;
                }
                Instr::Inc { reg } | Instr::Dec { reg } => {
                    new_in |= 1u64 << reg;
                }
                Instr::Add { lhs, rhs, .. }
                | Instr::Sub { lhs, rhs, .. }
                | Instr::Mul { lhs, rhs, .. }
                | Instr::LtJumpFalse { lhs, rhs, .. }
                | Instr::LeJumpFalse { lhs, rhs, .. } => {
                    new_in |= (1u64 << lhs) | (1u64 << rhs);
                }
                Instr::CallKnown {
                    args_start, argc, ..
                } => {
                    for i in 0..argc {
                        new_in |= 1u64 << (args_start + i);
                    }
                }
                Instr::BitAnd { .. }
                | Instr::BitOr { .. }
                | Instr::BitXor { .. }
                | Instr::Shl { .. }
                | Instr::Shr { .. }
                | Instr::BitNot { .. }
                | Instr::LoadInt { .. }
                | Instr::Jump { .. }
                | Instr::Nop => {}
                _ => unreachable!("excluded by is_pure_int_eligible"),
            }

            if new_in != live_in[pc] {
                live_in[pc] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

#[inline]
fn i32_in_range(lo: i64, hi: i64) -> Option<I32Range> {
    if lo >= i64::from(i32::MIN) && hi <= i64::from(i32::MAX) {
        Some(I32Range {
            min: lo as i32,
            max: hi as i32,
        })
    } else {
        None
    }
}

#[inline]
fn refine_lt(bounds: &mut [I32Range], lhs: u16, rhs: u16) -> bool {
    if lhs == rhs {
        return false;
    }
    let a = bounds[lhs as usize];
    let b = bounds[rhs as usize];
    if b.max == i32::MIN || a.min == i32::MAX {
        return false;
    }
    let new_a_max = a.max.min(b.max - 1);
    let new_b_min = b.min.max(a.min + 1);
    if a.min > new_a_max || new_b_min > b.max {
        return false;
    }
    bounds[lhs as usize].max = new_a_max;
    bounds[rhs as usize].min = new_b_min;
    true
}

#[inline]
fn refine_ge(bounds: &mut [I32Range], lhs: u16, rhs: u16) -> bool {
    if lhs == rhs {
        return true;
    }
    let a = bounds[lhs as usize];
    let b = bounds[rhs as usize];
    let new_a_min = a.min.max(b.min);
    let new_b_max = b.max.min(a.max);
    if new_a_min > a.max || b.min > new_b_max {
        return false;
    }
    bounds[lhs as usize].min = new_a_min;
    bounds[rhs as usize].max = new_b_max;
    true
}

#[inline]
fn refine_le(bounds: &mut [I32Range], lhs: u16, rhs: u16) -> bool {
    if lhs == rhs {
        return true;
    }
    let a = bounds[lhs as usize];
    let b = bounds[rhs as usize];
    let new_a_max = a.max.min(b.max);
    let new_b_min = b.min.max(a.min);
    if a.min > new_a_max || new_b_min > b.max {
        return false;
    }
    bounds[lhs as usize].max = new_a_max;
    bounds[rhs as usize].min = new_b_min;
    true
}

#[inline]
fn refine_gt(bounds: &mut [I32Range], lhs: u16, rhs: u16) -> bool {
    if lhs == rhs {
        return false;
    }
    let a = bounds[lhs as usize];
    let b = bounds[rhs as usize];
    if b.min == i32::MAX || a.max == i32::MIN {
        return false;
    }
    let new_a_min = a.min.max(b.min + 1);
    let new_b_max = b.max.min(a.max - 1);
    if new_a_min > a.max || b.min > new_b_max {
        return false;
    }
    bounds[lhs as usize].min = new_a_min;
    bounds[rhs as usize].max = new_b_max;
    true
}

#[inline]
fn refine_lt_imm(bounds: &mut [I32Range], lhs: u16, imm: i16) -> bool {
    let a = bounds[lhs as usize];
    let new_a_max = a.max.min(i32::from(imm) - 1);
    if a.min > new_a_max {
        return false;
    }
    bounds[lhs as usize].max = new_a_max;
    true
}

#[inline]
fn refine_ge_imm(bounds: &mut [I32Range], lhs: u16, imm: i16) -> bool {
    let a = bounds[lhs as usize];
    let new_a_min = a.min.max(i32::from(imm));
    if new_a_min > a.max {
        return false;
    }
    bounds[lhs as usize].min = new_a_min;
    true
}

fn merge_target_bounds(
    target_pc: usize,
    state: &[I32Range],
    target_slot: &[u32],
    block_bounds: &mut [I32Range],
    block_init: &mut [bool],
    num_regs: usize,
) {
    let Some(&slot) = target_slot.get(target_pc) else {
        return;
    };
    if slot == u32::MAX {
        return;
    }
    let slot = slot as usize;
    let base = slot * num_regs;
    let dst = &mut block_bounds[base..base + num_regs];
    if !block_init[slot] {
        dst.copy_from_slice(state);
        block_init[slot] = true;
    } else {
        for (d, &s) in dst.iter_mut().zip(state.iter()) {
            *d = d.join(s);
        }
    }
}

/// Maximum bytecode length for 1-level self-recursion inlining in pure-`i32` twins.
const MAX_SELF_INLINE_CODE_LEN: usize = 24;

/// Bound native frames independently of the VM's logical stack limit.
/// On exhaustion the pure computation restarts in the VM with its original inputs.
pub(crate) const MAX_I32_DEPTH: u32 = 64;

/// The only calls permitted by `is_pure_int_body` are exact-arity self calls.
fn pure_i32_has_self_call(proto: &FunctionProto) -> bool {
    proto
        .code
        .iter()
        .any(|instr| matches!(instr, Instr::CallKnown { .. }))
}

#[derive(Clone, Copy)]
enum TailAddOperand {
    /// Direct tail self-call (`return self(args)`).
    None,
    /// Additive tail self-call (`return other + self(args)` or `self(args) + other`).
    Reg(u16),
    /// Constant-offset tail self-call (`return self(args) + imm` or `self(args) - imm`).
    Imm(i32),
}

#[derive(Clone, Copy)]
struct TailSelfCall {
    /// Last instruction PC consumed by the tail-call backedge (inclusive).
    end_pc: usize,
    operand: TailAddOperand,
}

#[derive(Clone, Copy)]
struct TailLoopPlan {
    /// Whether any loopified tail self-call accumulates an additive term.
    needs_acc: bool,
}

#[derive(Clone, Copy)]
enum BaseVal {
    Param(u8),
    Const(i32),
}

#[derive(Clone, Copy)]
struct BaseCaseGuard {
    cc: IntCC,
    lhs: BaseVal,
    rhs: BaseVal,
    ret: BaseVal,
}

struct TailLoopState {
    header: Block,
    acc_var: Option<Variable>,
}

/// Recognizes a trivial entry base-case guard at PC 0 (`if (a < b) return r;`
/// or `if (a <= b) return r;`) so non-tail self-calls inside a tail-loopified
/// pure-`i32` twin can short-circuit leaf calls without a recursive call frame.
fn match_entry_base_case(proto: &FunctionProto, target_slot: &[u32]) -> Option<BaseCaseGuard> {
    let arity = proto.arity as usize;
    let code = &proto.code;
    let mut reg_vals: [(u16, BaseVal); 4] = [(0, BaseVal::Const(0)); 4];
    let mut val_len = 0usize;

    let resolve = |reg: u16, reg_vals: &[(u16, BaseVal)]| -> Option<BaseVal> {
        if (reg as usize) < arity {
            Some(BaseVal::Param(reg as u8))
        } else {
            reg_vals
                .iter()
                .rev()
                .find(|&&(r, _)| r == reg)
                .map(|&(_, v)| v)
        }
    };

    let mut pc = 0usize;
    let (cc, lhs, rhs) = loop {
        if pc >= code.len() || (pc > 0 && target_slot[pc] != u32::MAX) {
            return None;
        }
        match code[pc] {
            Instr::Nop => pc += 1,
            Instr::LoadInt { dst, imm } if (dst as usize) >= arity => {
                if val_len == reg_vals.len() {
                    return None;
                }
                reg_vals[val_len] = (dst, BaseVal::Const(imm));
                val_len += 1;
                pc += 1;
            }
            Instr::LtIntImmJumpFalse { lhs, imm, .. } => {
                let l = resolve(lhs, &reg_vals[..val_len])?;
                pc += 1;
                break (IntCC::SignedLessThan, l, BaseVal::Const(i32::from(imm)));
            }
            Instr::LtJumpFalse { lhs, rhs, .. } => {
                let l = resolve(lhs, &reg_vals[..val_len])?;
                let r = resolve(rhs, &reg_vals[..val_len])?;
                pc += 1;
                break (IntCC::SignedLessThan, l, r);
            }
            Instr::LeJumpFalse { lhs, rhs, .. } => {
                let l = resolve(lhs, &reg_vals[..val_len])?;
                let r = resolve(rhs, &reg_vals[..val_len])?;
                pc += 1;
                break (IntCC::SignedLessThanOrEqual, l, r);
            }
            _ => return None,
        }
    };

    loop {
        if pc >= code.len() || target_slot[pc] != u32::MAX {
            return None;
        }
        match code[pc] {
            Instr::Nop => pc += 1,
            Instr::LoadInt { dst, imm } if (dst as usize) >= arity => {
                if val_len == reg_vals.len() {
                    return None;
                }
                reg_vals[val_len] = (dst, BaseVal::Const(imm));
                val_len += 1;
                pc += 1;
            }
            Instr::Move { dst, src } if (dst as usize) >= arity => {
                let v = resolve(src, &reg_vals[..val_len])?;
                if val_len == reg_vals.len() {
                    return None;
                }
                reg_vals[val_len] = (dst, v);
                val_len += 1;
                pc += 1;
            }
            Instr::Return { val } => {
                let ret = resolve(val, &reg_vals[..val_len])?;
                return Some(BaseCaseGuard { cc, lhs, rhs, ret });
            }
            _ => return None,
        }
    }
}

/// Checks whether the `CallKnown` at `call_pc` is a tail self-call or an
/// associative additive-accumulator tail self-call (`return self(args)` or
/// `return other + self(args)` / `return self(args) + imm`).
fn match_tail_self_call(
    code: &[Instr],
    target_slot: &[u32],
    call_pc: usize,
) -> Option<TailSelfCall> {
    let Instr::CallKnown { dst: call_dst, .. } = code[call_pc] else {
        return None;
    };
    let mut call_regs = [call_dst; 8];
    let mut call_reg_len = 1usize;
    let mut cur_reg = call_dst;
    let mut pc = call_pc + 1;

    let (operand, mut cur_res) = loop {
        if pc >= code.len() {
            return None;
        }
        if target_slot[pc] != u32::MAX {
            if let Instr::Return { val } = code[pc]
                && val == cur_reg
            {
                return Some(TailSelfCall {
                    end_pc: pc - 1,
                    operand: TailAddOperand::None,
                });
            }
            return None;
        }
        match code[pc] {
            Instr::Nop => pc += 1,
            Instr::Move { dst, src } if src == cur_reg => {
                if !call_regs[..call_reg_len].contains(&dst) {
                    if call_reg_len == call_regs.len() {
                        return None;
                    }
                    call_regs[call_reg_len] = dst;
                    call_reg_len += 1;
                }
                cur_reg = dst;
                pc += 1;
            }
            Instr::Return { val } if val == cur_reg => {
                return Some(TailSelfCall {
                    end_pc: pc,
                    operand: TailAddOperand::None,
                });
            }
            Instr::Jump { target } if matches!(code.get(target as usize), Some(&Instr::Return { val }) if val == cur_reg) =>
            {
                return Some(TailSelfCall {
                    end_pc: pc,
                    operand: TailAddOperand::None,
                });
            }
            Instr::Add { dst, lhs, rhs } => {
                let op = if lhs == cur_reg && !call_regs[..call_reg_len].contains(&rhs) {
                    TailAddOperand::Reg(rhs)
                } else if rhs == cur_reg && !call_regs[..call_reg_len].contains(&lhs) {
                    TailAddOperand::Reg(lhs)
                } else {
                    return None;
                };
                pc += 1;
                break (op, dst);
            }
            Instr::AddIntImm { dst, lhs, imm } if lhs == cur_reg => {
                pc += 1;
                break (TailAddOperand::Imm(i32::from(imm)), dst);
            }
            Instr::SubIntImm { dst, lhs, imm } if lhs == cur_reg => {
                pc += 1;
                break (TailAddOperand::Imm(-i32::from(imm)), dst);
            }
            _ => return None,
        }
    };

    loop {
        if pc >= code.len() {
            return None;
        }
        if target_slot[pc] != u32::MAX {
            if let Instr::Return { val } = code[pc]
                && val == cur_res
            {
                return Some(TailSelfCall {
                    end_pc: pc - 1,
                    operand,
                });
            }
            return None;
        }
        match code[pc] {
            Instr::Nop => pc += 1,
            Instr::Move { dst, src } if src == cur_res => {
                cur_res = dst;
                pc += 1;
            }
            Instr::Return { val } if val == cur_res => {
                return Some(TailSelfCall {
                    end_pc: pc,
                    operand,
                });
            }
            Instr::Jump { target } if matches!(code.get(target as usize), Some(&Instr::Return { val }) if val == cur_res) =>
            {
                return Some(TailSelfCall {
                    end_pc: pc,
                    operand,
                });
            }
            _ => return None,
        }
    }
}

fn analyze_tail_loop(code: &[Instr], target_slot: &[u32]) -> Option<TailLoopPlan> {
    let mut any_tail = false;
    let mut needs_acc = false;
    for pc in 0..code.len() {
        if let Some(tail) = match_tail_self_call(code, target_slot, pc) {
            any_tail = true;
            if !matches!(tail.operand, TailAddOperand::None) {
                needs_acc = true;
            }
        }
    }
    any_tail.then_some(TailLoopPlan { needs_acc })
}

/// Reusable lowering buffers for a 1-level inlined pure-`i32` self-call body.
#[derive(Default)]
struct PureI32BodyScratch {
    pc_blocks: Vec<Option<Block>>,
    vars: Vec<Variable>,
    block_bounds: Vec<I32Range>,
    block_init: Vec<bool>,
    cur_bounds: Vec<I32Range>,
    taken_bounds: Vec<I32Range>,
}

impl PureI32BodyScratch {
    fn as_frame(&mut self) -> PureI32Frame<'_> {
        PureI32Frame {
            pc_blocks: &mut self.pc_blocks,
            vars: &mut self.vars,
            block_bounds: &mut self.block_bounds,
            block_init: &mut self.block_init,
            cur_bounds: &mut self.cur_bounds,
            taken_bounds: &mut self.taken_bounds,
        }
    }
}

struct PureI32Frame<'a> {
    pc_blocks: &'a mut Vec<Option<Block>>,
    vars: &'a mut Vec<Variable>,
    block_bounds: &'a mut Vec<I32Range>,
    block_init: &'a mut Vec<bool>,
    cur_bounds: &'a mut Vec<I32Range>,
    taken_bounds: &'a mut Vec<I32Range>,
}

struct PureI32Shared<'a> {
    proto: &'a FunctionProto,
    self_ifid: ClFuncId,
    cl_module: &'a mut dyn ClModule,
    live_in: &'a [u64],
    target_slot: &'a [u32],
    has_backedge: &'a [bool],
    entry_consts: &'a [EntryConst],
    target_count: usize,
    zero_i32: Value,
    tail_loop: Option<TailLoopPlan>,
    base_guard: Option<BaseCaseGuard>,
    self_ref: Option<FuncRef>,
    remaining: Option<Value>,
    deopt_block: Option<Block>,
}

#[inline]
fn get_pure_i32_deopt(b: &mut FunctionBuilder<'_>, slot: &mut Option<Block>) -> Block {
    *slot.get_or_insert_with(|| {
        let blk = b.create_block();
        b.set_cold_block(blk);
        blk
    })
}

fn emit_pure_i32_self_call(
    b: &mut FunctionBuilder<'_>,
    shared: &mut PureI32Shared<'_>,
    args: &[Value],
) -> Value {
    let callee = *shared.self_ref.get_or_insert_with(|| {
        shared
            .cl_module
            .declare_func_in_func(shared.self_ifid, b.func)
    });
    let remaining = shared.remaining.expect("recursive twin depth");
    let next = b.ins().iadd_imm_s(remaining, -1);
    let exhausted = b.ins().icmp_imm_s(IntCC::Equal, next, 0);
    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
    let recurse = b.create_block();
    b.ins().brif(exhausted, deopt, &[], recurse, &[]);
    b.switch_to_block(recurse);
    let mut params = [next; MAX_DIRECT_ARITY as usize + 1];
    params[..args.len()].copy_from_slice(args);
    let call = b.ins().call(callee, &params[..=args.len()]);
    let raw = b.inst_results(call)[0];
    let is_deopt = b.ins().icmp_imm_s(IntCC::SignedLessThan, raw, 0);
    let ok = b.create_block();
    b.ins().brif(is_deopt, deopt, &[], ok, &[]);
    b.switch_to_block(ok);
    b.ins().ireduce(types::I32, raw)
}

/// Lowers one instance of a pure-`i32` function body (either the outer function
/// or a 1-level inlined self-call when `return_merge` is `Some`).
#[allow(clippy::too_many_arguments)]
fn lower_pure_i32_body(
    b: &mut FunctionBuilder<'_>,
    shared: &mut PureI32Shared<'_>,
    frame: &mut PureI32Frame<'_>,
    init_params: &[Value],
    init_bounds: &[I32Range],
    mut inline_scratch: Option<&mut PureI32BodyScratch>,
    return_merge: Option<Block>,
) {
    let proto = shared.proto;
    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;

    frame.pc_blocks.clear();
    frame.pc_blocks.resize(code_len + 1, None);
    // A back edge to PC 0 must enter the loop after parameter initialization.
    // Cranelift reserves the function entry block for the caller.
    for &instr in &proto.code {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            if t >= frame.pc_blocks.len() {
                frame.pc_blocks.resize(t + 1, None);
            }
            frame.pc_blocks[t].get_or_insert_with(|| b.create_block());
        }
    }

    frame.block_bounds.clear();
    frame
        .block_bounds
        .resize(shared.target_count * num_regs, I32Range::TOP);
    frame.block_init.clear();
    frame.block_init.resize(shared.target_count, false);
    if return_merge.is_none() {
        for pc in 0..code_len {
            if shared.has_backedge[pc] {
                let slot = shared.target_slot[pc] as usize;
                let base = slot * num_regs;
                for (r, &ec) in shared.entry_consts.iter().enumerate() {
                    if let EntryConst::Const { load_pc, imm } = ec
                        && load_pc < pc
                    {
                        frame.block_bounds[base + r] = I32Range::constant(imm);
                    }
                }
                frame.block_init[slot] = true;
            }
        }
    }

    frame.cur_bounds.clear();
    frame.cur_bounds.resize(num_regs, I32Range::TOP);
    frame.vars.clear();
    frame.vars.reserve(num_regs);
    let tail_state = if return_merge.is_none()
        && let Some(plan) = shared.tail_loop
    {
        let header = b.create_block();
        for _ in 0..init_params.len() {
            b.append_block_param(header, types::I32);
        }
        if plan.needs_acc {
            b.append_block_param(header, types::I32);
        }
        b.append_block_param(header, types::I32);

        let iter_init = shared.remaining.expect("recursive twin depth");
        let mut jump_args = [BlockArg::from(shared.zero_i32); MAX_DIRECT_ARITY as usize + 2];
        let mut arg_len = 0usize;
        for &p in init_params {
            jump_args[arg_len] = p.into();
            arg_len += 1;
        }
        if plan.needs_acc {
            jump_args[arg_len] = shared.zero_i32.into();
            arg_len += 1;
        }
        jump_args[arg_len] = iter_init.into();
        arg_len += 1;
        b.ins().jump(header, &jump_args[..arg_len]);
        b.switch_to_block(header);

        let hdr_params = b.block_params(header);
        let mut param_vals = [shared.zero_i32; MAX_DIRECT_ARITY as usize];
        param_vals[..init_params.len()].copy_from_slice(&hdr_params[..init_params.len()]);
        let acc_init = plan.needs_acc.then(|| hdr_params[init_params.len()]);
        let iter_param = hdr_params[init_params.len() + usize::from(plan.needs_acc)];

        for r in 0..proto.num_regs {
            let var = b.declare_var(types::I32);
            let init = if (r as usize) < init_params.len() {
                param_vals[r as usize]
            } else {
                shared.zero_i32
            };
            b.def_var(var, init);
            frame.vars.push(var);
        }

        let acc_var = acc_init.map(|val| {
            let v = b.declare_var(types::I32);
            b.def_var(v, val);
            v
        });
        // Tail and non-tail calls consume the same budget, even in a
        // function that uses both forms of recursion.
        shared.remaining = Some(iter_param);
        Some(TailLoopState { header, acc_var })
    } else {
        for r in 0..proto.num_regs {
            let var = b.declare_var(types::I32);
            let init = if (r as usize) < init_params.len() {
                frame.cur_bounds[r as usize] = init_bounds[r as usize];
                init_params[r as usize]
            } else {
                shared.zero_i32
            };
            b.def_var(var, init);
            frame.vars.push(var);
        }
        None
    };

    let mut cur_feasible = true;
    let mut terminated = false;
    let mut pc = 0usize;
    while pc < code_len {
        let instr = proto.code[pc];
        if let Some(blk) = frame.pc_blocks[pc] {
            if !terminated {
                if cur_feasible {
                    merge_target_bounds(
                        pc,
                        frame.cur_bounds,
                        shared.target_slot,
                        frame.block_bounds,
                        frame.block_init,
                        num_regs,
                    );
                }
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            terminated = false;
            let slot = shared.target_slot[pc] as usize;
            if frame.block_init[slot] {
                let base = slot * num_regs;
                frame
                    .cur_bounds
                    .copy_from_slice(&frame.block_bounds[base..base + num_regs]);
                cur_feasible = true;
            } else {
                frame.cur_bounds.fill(I32Range::TOP);
                cur_feasible = false;
            }
        }
        if terminated {
            pc += 1;
            continue;
        }

        let bitwise_only_after = |dst: u16| -> bool {
            if shared.live_in.is_empty() {
                return false;
            }
            let next_live = shared.live_in.get(pc + 1).copied().unwrap_or(0);
            (next_live & (1u64 << dst)) == 0
        };

        match instr {
            Instr::LoadInt { dst, imm } => {
                let v = if imm == 0 {
                    shared.zero_i32
                } else {
                    b.ins().iconst(types::I32, i64::from(imm))
                };
                b.def_var(frame.vars[dst as usize], v);
                frame.cur_bounds[dst as usize] = I32Range::constant(imm);
            }
            // Every register holds an int32 Number, so `ToNumeric` is a copy.
            Instr::Move { dst, src } | Instr::ToNumeric { dst, src } => {
                let v = b.use_var(frame.vars[src as usize]);
                b.def_var(frame.vars[dst as usize], v);
                frame.cur_bounds[dst as usize] = frame.cur_bounds[src as usize];
            }
            Instr::Add { dst, lhs, rhs } => {
                let a_range = frame.cur_bounds[lhs as usize];
                let b_range = frame.cur_bounds[rhs as usize];
                let exact = i32_in_range(
                    i64::from(a_range.min) + i64::from(b_range.min),
                    i64::from(a_range.max) + i64::from(b_range.max),
                );
                let a = b.use_var(frame.vars[lhs as usize]);
                let c = b.use_var(frame.vars[rhs as usize]);
                let sum = if exact.is_some() || bitwise_only_after(dst) {
                    b.ins().iadd(a, c)
                } else {
                    let (sum, ovf) = b.ins().sadd_overflow(a, c);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(ovf, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    sum
                };
                b.def_var(frame.vars[dst as usize], sum);
                frame.cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
            }
            Instr::AddIntImm { dst, lhs, imm } => {
                let a_range = frame.cur_bounds[lhs as usize];
                let exact = i32_in_range(
                    i64::from(a_range.min) + i64::from(imm),
                    i64::from(a_range.max) + i64::from(imm),
                );
                let a = b.use_var(frame.vars[lhs as usize]);
                let sum = if exact.is_some() || bitwise_only_after(dst) {
                    b.ins().iadd_imm_s(a, i64::from(imm))
                } else {
                    let c = b.ins().iconst(types::I32, i64::from(imm));
                    let (sum, ovf) = b.ins().sadd_overflow(a, c);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(ovf, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    sum
                };
                b.def_var(frame.vars[dst as usize], sum);
                frame.cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
            }
            Instr::Sub { dst, lhs, rhs } => {
                let a_range = frame.cur_bounds[lhs as usize];
                let b_range = frame.cur_bounds[rhs as usize];
                let exact = i32_in_range(
                    i64::from(a_range.min) - i64::from(b_range.max),
                    i64::from(a_range.max) - i64::from(b_range.min),
                );
                let a = b.use_var(frame.vars[lhs as usize]);
                let c = b.use_var(frame.vars[rhs as usize]);
                let diff = if exact.is_some() || bitwise_only_after(dst) {
                    b.ins().isub(a, c)
                } else {
                    let (diff, ovf) = b.ins().ssub_overflow(a, c);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(ovf, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    diff
                };
                b.def_var(frame.vars[dst as usize], diff);
                frame.cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
            }
            Instr::SubIntImm { dst, lhs, imm } => {
                let a_range = frame.cur_bounds[lhs as usize];
                let exact = i32_in_range(
                    i64::from(a_range.min) - i64::from(imm),
                    i64::from(a_range.max) - i64::from(imm),
                );
                let a = b.use_var(frame.vars[lhs as usize]);
                let diff = if exact.is_some() || bitwise_only_after(dst) {
                    b.ins().iadd_imm_s(a, -i64::from(imm))
                } else {
                    let c = b.ins().iconst(types::I32, i64::from(imm));
                    let (diff, ovf) = b.ins().ssub_overflow(a, c);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(ovf, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    diff
                };
                b.def_var(frame.vars[dst as usize], diff);
                frame.cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
            }
            Instr::Mul { dst, lhs, rhs } => {
                let a_range = frame.cur_bounds[lhs as usize];
                let b_range = frame.cur_bounds[rhs as usize];
                let p1 = i64::from(a_range.min) * i64::from(b_range.min);
                let p2 = i64::from(a_range.min) * i64::from(b_range.max);
                let p3 = i64::from(a_range.max) * i64::from(b_range.min);
                let p4 = i64::from(a_range.max) * i64::from(b_range.max);
                let exact_no_ovf =
                    i32_in_range(p1.min(p2).min(p3).min(p4), p1.max(p2).max(p3).max(p4));
                let a_zero = a_range.min <= 0 && a_range.max >= 0;
                let a_neg = a_range.min < 0;
                let b_zero = b_range.min <= 0 && b_range.max >= 0;
                let b_neg = b_range.min < 0;
                let can_be_neg_zero = (a_zero && b_neg) || (b_zero && a_neg);
                let exact = if !can_be_neg_zero { exact_no_ovf } else { None };
                let wrapping_safe = bitwise_only_after(dst)
                    && a_range.max_abs() * b_range.max_abs() <= MAX_EXACT_F64_MUL_ABS;
                let prod = if exact.is_some() || wrapping_safe {
                    if let Some(imm) = b_range.as_const() {
                        let a = b.use_var(frame.vars[lhs as usize]);
                        b.ins().imul_imm_s(a, i64::from(imm))
                    } else if let Some(imm) = a_range.as_const() {
                        let c = b.use_var(frame.vars[rhs as usize]);
                        b.ins().imul_imm_s(c, i64::from(imm))
                    } else {
                        let a = b.use_var(frame.vars[lhs as usize]);
                        let c = b.use_var(frame.vars[rhs as usize]);
                        b.ins().imul(a, c)
                    }
                } else {
                    let a = b.use_var(frame.vars[lhs as usize]);
                    let c = b.use_var(frame.vars[rhs as usize]);
                    let (prod, mut ovf) = b.ins().smul_overflow(a, c);
                    if can_be_neg_zero {
                        let is_zero = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                        let neg_bits = b.ins().bor(a, c);
                        let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, neg_bits, 0);
                        let neg_zero = b.ins().band(is_zero, any_neg);
                        ovf = b.ins().bor(ovf, neg_zero);
                    }
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(ovf, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    prod
                };
                b.def_var(frame.vars[dst as usize], prod);
                frame.cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
            }
            Instr::BitAnd { dst, lhs, rhs } => {
                let a = b.use_var(frame.vars[lhs as usize]);
                let c = b.use_var(frame.vars[rhs as usize]);
                let r = b.ins().band(a, c);
                b.def_var(frame.vars[dst as usize], r);
                frame.cur_bounds[dst as usize] = I32Range::TOP;
            }
            Instr::BitOr { dst, lhs, rhs } => {
                if frame.cur_bounds[rhs as usize].as_const() == Some(0) {
                    let a = b.use_var(frame.vars[lhs as usize]);
                    b.def_var(frame.vars[dst as usize], a);
                    frame.cur_bounds[dst as usize] = frame.cur_bounds[lhs as usize];
                } else if frame.cur_bounds[lhs as usize].as_const() == Some(0) {
                    let c = b.use_var(frame.vars[rhs as usize]);
                    b.def_var(frame.vars[dst as usize], c);
                    frame.cur_bounds[dst as usize] = frame.cur_bounds[rhs as usize];
                } else {
                    let a = b.use_var(frame.vars[lhs as usize]);
                    let c = b.use_var(frame.vars[rhs as usize]);
                    let r = b.ins().bor(a, c);
                    b.def_var(frame.vars[dst as usize], r);
                    frame.cur_bounds[dst as usize] = I32Range::TOP;
                }
            }
            Instr::BitXor { dst, lhs, rhs } => {
                let a = b.use_var(frame.vars[lhs as usize]);
                let c = b.use_var(frame.vars[rhs as usize]);
                let r = b.ins().bxor(a, c);
                b.def_var(frame.vars[dst as usize], r);
                frame.cur_bounds[dst as usize] = I32Range::TOP;
            }
            Instr::Shl { dst, lhs, rhs } => {
                let a = b.use_var(frame.vars[lhs as usize]);
                let r = if let Some(shift) = frame.cur_bounds[rhs as usize].as_const() {
                    b.ins().ishl_imm_s(a, i64::from(shift & 0x1f))
                } else {
                    let c = b.use_var(frame.vars[rhs as usize]);
                    let amt = b.ins().band_imm_s(c, 0x1f);
                    b.ins().ishl(a, amt)
                };
                b.def_var(frame.vars[dst as usize], r);
                frame.cur_bounds[dst as usize] = I32Range::TOP;
            }
            Instr::Shr { dst, lhs, rhs } => {
                let a = b.use_var(frame.vars[lhs as usize]);
                let r = if let Some(shift) = frame.cur_bounds[rhs as usize].as_const() {
                    b.ins().sshr_imm_s(a, i64::from(shift & 0x1f))
                } else {
                    let c = b.use_var(frame.vars[rhs as usize]);
                    let amt = b.ins().band_imm_s(c, 0x1f);
                    b.ins().sshr(a, amt)
                };
                b.def_var(frame.vars[dst as usize], r);
                frame.cur_bounds[dst as usize] = I32Range::TOP;
            }
            Instr::BitNot { dst, src } => {
                let a = b.use_var(frame.vars[src as usize]);
                let r = b.ins().bnot(a);
                b.def_var(frame.vars[dst as usize], r);
                frame.cur_bounds[dst as usize] = I32Range::TOP;
            }
            Instr::Inc { reg } => {
                let a_range = frame.cur_bounds[reg as usize];
                let exact = i32_in_range(i64::from(a_range.min) + 1, i64::from(a_range.max) + 1);
                let a = b.use_var(frame.vars[reg as usize]);
                let sum = if exact.is_some() || bitwise_only_after(reg) {
                    b.ins().iadd_imm_s(a, 1)
                } else {
                    let one = b.ins().iconst(types::I32, 1);
                    let (sum, ovf) = b.ins().sadd_overflow(a, one);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(ovf, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    sum
                };
                b.def_var(frame.vars[reg as usize], sum);
                frame.cur_bounds[reg as usize] = exact.unwrap_or(I32Range::TOP);
            }
            Instr::Dec { reg } => {
                let a_range = frame.cur_bounds[reg as usize];
                let exact = i32_in_range(i64::from(a_range.min) - 1, i64::from(a_range.max) - 1);
                let a = b.use_var(frame.vars[reg as usize]);
                let diff = if exact.is_some() || bitwise_only_after(reg) {
                    b.ins().iadd_imm_s(a, -1)
                } else {
                    let one = b.ins().iconst(types::I32, 1);
                    let (diff, ovf) = b.ins().ssub_overflow(a, one);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(ovf, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    diff
                };
                b.def_var(frame.vars[reg as usize], diff);
                frame.cur_bounds[reg as usize] = exact.unwrap_or(I32Range::TOP);
            }
            Instr::Neg { dst, src } => {
                let a_range = frame.cur_bounds[src as usize];
                let exact = if a_range.min > i32::MIN && (a_range.min > 0 || a_range.max < 0) {
                    Some(I32Range {
                        min: -a_range.max,
                        max: -a_range.min,
                    })
                } else {
                    None
                };
                let a = b.use_var(frame.vars[src as usize]);
                let r = if exact.is_some() || bitwise_only_after(dst) {
                    b.ins().ineg(a)
                } else {
                    let is_zero = b.ins().icmp_imm_s(IntCC::Equal, a, 0);
                    let is_min = b.ins().icmp_imm_s(IntCC::Equal, a, i64::from(i32::MIN));
                    let bad = b.ins().bor(is_zero, is_min);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(bad, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    b.ins().ineg(a)
                };
                b.def_var(frame.vars[dst as usize], r);
                frame.cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
            }
            Instr::Jump { target } => {
                let target_pc = target as usize;
                if cur_feasible && target_pc > pc {
                    merge_target_bounds(
                        target_pc,
                        frame.cur_bounds,
                        shared.target_slot,
                        frame.block_bounds,
                        frame.block_init,
                        num_regs,
                    );
                }
                b.ins().jump(frame.pc_blocks[target_pc].unwrap(), &[]);
                terminated = true;
            }
            Instr::LtJumpFalse { lhs, rhs, target } => {
                let target_pc = target as usize;
                if cur_feasible {
                    if target_pc > pc {
                        frame.taken_bounds.clear();
                        frame.taken_bounds.extend_from_slice(frame.cur_bounds);
                        if refine_ge(frame.taken_bounds, lhs, rhs) {
                            merge_target_bounds(
                                target_pc,
                                frame.taken_bounds,
                                shared.target_slot,
                                frame.block_bounds,
                                frame.block_init,
                                num_regs,
                            );
                        }
                    }
                    if !refine_lt(frame.cur_bounds, lhs, rhs) {
                        cur_feasible = false;
                        frame.cur_bounds.fill(I32Range::TOP);
                    }
                }
                let a = b.use_var(frame.vars[lhs as usize]);
                let c = b.use_var(frame.vars[rhs as usize]);
                let cond = b.ins().icmp(IntCC::SignedLessThan, a, c);
                if let Some(cont_block) = return_merge
                    && tail_state.as_ref().is_none_or(|t| t.acc_var.is_none())
                    && pc + 1 < code_len
                    && frame.pc_blocks[pc + 1].is_none()
                    && let Instr::Return { val } = proto.code[pc + 1]
                {
                    let ret_v = b.use_var(frame.vars[val as usize]);
                    b.ins().brif(
                        cond,
                        cont_block,
                        &[ret_v.into()],
                        frame.pc_blocks[target_pc].unwrap(),
                        &[],
                    );
                    terminated = true;
                    pc += 1;
                } else {
                    let fall = b.create_block();
                    b.ins()
                        .brif(cond, fall, &[], frame.pc_blocks[target_pc].unwrap(), &[]);
                    b.switch_to_block(fall);
                }
            }
            Instr::LeJumpFalse { lhs, rhs, target } => {
                let target_pc = target as usize;
                if cur_feasible {
                    if target_pc > pc {
                        frame.taken_bounds.clear();
                        frame.taken_bounds.extend_from_slice(frame.cur_bounds);
                        if refine_gt(frame.taken_bounds, lhs, rhs) {
                            merge_target_bounds(
                                target_pc,
                                frame.taken_bounds,
                                shared.target_slot,
                                frame.block_bounds,
                                frame.block_init,
                                num_regs,
                            );
                        }
                    }
                    if !refine_le(frame.cur_bounds, lhs, rhs) {
                        cur_feasible = false;
                        frame.cur_bounds.fill(I32Range::TOP);
                    }
                }
                let a = b.use_var(frame.vars[lhs as usize]);
                let c = b.use_var(frame.vars[rhs as usize]);
                let cond = b.ins().icmp(IntCC::SignedLessThanOrEqual, a, c);
                if let Some(cont_block) = return_merge
                    && tail_state.as_ref().is_none_or(|t| t.acc_var.is_none())
                    && pc + 1 < code_len
                    && frame.pc_blocks[pc + 1].is_none()
                    && let Instr::Return { val } = proto.code[pc + 1]
                {
                    let ret_v = b.use_var(frame.vars[val as usize]);
                    b.ins().brif(
                        cond,
                        cont_block,
                        &[ret_v.into()],
                        frame.pc_blocks[target_pc].unwrap(),
                        &[],
                    );
                    terminated = true;
                    pc += 1;
                } else {
                    let fall = b.create_block();
                    b.ins()
                        .brif(cond, fall, &[], frame.pc_blocks[target_pc].unwrap(), &[]);
                    b.switch_to_block(fall);
                }
            }
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                let target_pc = target as usize;
                if cur_feasible {
                    if target_pc > pc {
                        frame.taken_bounds.clear();
                        frame.taken_bounds.extend_from_slice(frame.cur_bounds);
                        if refine_ge_imm(frame.taken_bounds, lhs, imm) {
                            merge_target_bounds(
                                target_pc,
                                frame.taken_bounds,
                                shared.target_slot,
                                frame.block_bounds,
                                frame.block_init,
                                num_regs,
                            );
                        }
                    }
                    if !refine_lt_imm(frame.cur_bounds, lhs, imm) {
                        cur_feasible = false;
                        frame.cur_bounds.fill(I32Range::TOP);
                    }
                }
                let a = b.use_var(frame.vars[lhs as usize]);
                let cond = b.ins().icmp_imm_s(IntCC::SignedLessThan, a, i64::from(imm));
                if let Some(cont_block) = return_merge
                    && tail_state.as_ref().is_none_or(|t| t.acc_var.is_none())
                    && pc + 1 < code_len
                    && frame.pc_blocks[pc + 1].is_none()
                    && let Instr::Return { val } = proto.code[pc + 1]
                {
                    let ret_v = b.use_var(frame.vars[val as usize]);
                    b.ins().brif(
                        cond,
                        cont_block,
                        &[ret_v.into()],
                        frame.pc_blocks[target_pc].unwrap(),
                        &[],
                    );
                    terminated = true;
                    pc += 1;
                } else {
                    let fall = b.create_block();
                    b.ins()
                        .brif(cond, fall, &[], frame.pc_blocks[target_pc].unwrap(), &[]);
                    b.switch_to_block(fall);
                }
            }
            Instr::CallKnown {
                dst,
                args_start,
                argc,
                ..
            } => {
                let mut call_args = [shared.zero_i32; MAX_DIRECT_ARITY as usize];
                let mut call_arg_bounds = [I32Range::TOP; MAX_DIRECT_ARITY as usize];
                for i in 0..argc as usize {
                    call_args[i] = b.use_var(frame.vars[args_start as usize + i]);
                    call_arg_bounds[i] = frame.cur_bounds[args_start as usize + i];
                }
                if let Some(tail_st) = tail_state.as_ref()
                    && let Some(tail) = match_tail_self_call(&proto.code, shared.target_slot, pc)
                {
                    let mut backedge_args =
                        [BlockArg::from(shared.zero_i32); MAX_DIRECT_ARITY as usize + 2];
                    let mut arg_len = 0usize;
                    for &arg in &call_args[..argc as usize] {
                        backedge_args[arg_len] = arg.into();
                        arg_len += 1;
                    }
                    if let Some(acc_var) = tail_st.acc_var {
                        let cur_acc = b.use_var(acc_var);
                        let next_acc = match tail.operand {
                            TailAddOperand::None | TailAddOperand::Imm(0) => cur_acc,
                            TailAddOperand::Reg(reg) => {
                                if frame.cur_bounds[reg as usize].as_const() == Some(0) {
                                    cur_acc
                                } else {
                                    let term = b.use_var(frame.vars[reg as usize]);
                                    let (sum, ovf) = b.ins().sadd_overflow(cur_acc, term);
                                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                                    let ok = b.create_block();
                                    b.ins().brif(ovf, deopt, &[], ok, &[]);
                                    b.switch_to_block(ok);
                                    sum
                                }
                            }
                            TailAddOperand::Imm(imm) => {
                                let term = b.ins().iconst(types::I32, i64::from(imm));
                                let (sum, ovf) = b.ins().sadd_overflow(cur_acc, term);
                                let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                                let ok = b.create_block();
                                b.ins().brif(ovf, deopt, &[], ok, &[]);
                                b.switch_to_block(ok);
                                sum
                            }
                        };
                        backedge_args[arg_len] = next_acc.into();
                        arg_len += 1;
                    }
                    let cur_iter = shared.remaining.expect("recursive twin depth");
                    let next_iter = b.ins().iadd_imm_s(cur_iter, -1);
                    backedge_args[arg_len] = next_iter.into();
                    arg_len += 1;
                    let hit_cap = b.ins().icmp_imm_s(IntCC::Equal, next_iter, 0);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    b.ins().brif(
                        hit_cap,
                        deopt,
                        &[],
                        tail_st.header,
                        &backedge_args[..arg_len],
                    );
                    terminated = true;
                    pc = tail.end_pc;
                } else {
                    let res_i32 = if let Some(inl) = inline_scratch.take() {
                        let cont_block = b.create_block();
                        b.append_block_param(cont_block, types::I32);
                        let mut inl_frame = inl.as_frame();
                        lower_pure_i32_body(
                            b,
                            shared,
                            &mut inl_frame,
                            &call_args[..argc as usize],
                            &call_arg_bounds[..argc as usize],
                            None,
                            Some(cont_block),
                        );
                        b.switch_to_block(cont_block);
                        b.block_params(cont_block)[0]
                    } else if let Some(guard) = shared.base_guard {
                        let eval_base_val = |b: &mut FunctionBuilder<'_>, bv: BaseVal| -> Value {
                            match bv {
                                BaseVal::Param(idx) => call_args[idx as usize],
                                BaseVal::Const(0) => shared.zero_i32,
                                BaseVal::Const(imm) => b.ins().iconst(types::I32, i64::from(imm)),
                            }
                        };
                        let cond = match (guard.lhs, guard.rhs) {
                            (BaseVal::Param(idx), BaseVal::Const(imm)) => b.ins().icmp_imm_s(
                                guard.cc,
                                call_args[idx as usize],
                                i64::from(imm),
                            ),
                            _ => {
                                let l = eval_base_val(b, guard.lhs);
                                let r = eval_base_val(b, guard.rhs);
                                b.ins().icmp(guard.cc, l, r)
                            }
                        };
                        let base_ret = eval_base_val(b, guard.ret);
                        let do_call = b.create_block();
                        let cont = b.create_block();
                        b.append_block_param(cont, types::I32);
                        b.ins().brif(cond, cont, &[base_ret.into()], do_call, &[]);

                        b.switch_to_block(do_call);
                        let reduced =
                            emit_pure_i32_self_call(b, shared, &call_args[..argc as usize]);
                        b.ins().jump(cont, &[reduced.into()]);

                        b.switch_to_block(cont);
                        b.block_params(cont)[0]
                    } else {
                        emit_pure_i32_self_call(b, shared, &call_args[..argc as usize])
                    };
                    b.def_var(frame.vars[dst as usize], res_i32);
                    frame.cur_bounds[dst as usize] = I32Range::TOP;
                }
            }
            Instr::Return { val } => {
                let mut v = b.use_var(frame.vars[val as usize]);
                if let Some(acc_var) = tail_state.as_ref().and_then(|t| t.acc_var) {
                    let acc = b.use_var(acc_var);
                    if frame.cur_bounds[val as usize].as_const() == Some(0) {
                        v = acc;
                    } else {
                        let (sum, ovf) = b.ins().sadd_overflow(acc, v);
                        let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                        if let Some(cont_block) = return_merge {
                            b.ins().brif(ovf, deopt, &[], cont_block, &[sum.into()]);
                            terminated = true;
                            pc += 1;
                            continue;
                        }
                        let ok = b.create_block();
                        b.ins().brif(ovf, deopt, &[], ok, &[]);
                        b.switch_to_block(ok);
                        v = sum;
                    }
                }
                if let Some(cont_block) = return_merge {
                    b.ins().jump(cont_block, &[v.into()]);
                } else {
                    let ext = b.ins().uextend(types::I64, v);
                    b.ins().return_(&[ext]);
                }
                terminated = true;
            }
            Instr::Nop => {}
            _ => unreachable!("excluded by is_pure_int_eligible"),
        }
        pc += 1;
    }

    if !terminated {
        let ret_val = tail_state
            .as_ref()
            .and_then(|t| t.acc_var)
            .map_or(shared.zero_i32, |acc_var| b.use_var(acc_var));
        if let Some(cont_block) = return_merge {
            b.ins().jump(cont_block, &[ret_val.into()]);
        } else {
            let ext = b.ins().uextend(types::I64, ret_val);
            b.ins().return_(&[ext]);
        }
    }
}

/// Lowers a pure numeric function into raw unboxed `i32` Cranelift SSA with
/// zero NaN-boxing overhead, exact hardware overflow deoptimization, wrapping
/// bitwise-consumed arithmetic, dominating-bounds overflow elision, tail and
/// additive-accumulator self-recursion loopification (with entry base-case
/// leaf short-circuiting), and 1-level self-recursion inlining for other small
/// loop-free recursive bodies.
fn lower_pure_i32_function(
    proto: &FunctionProto,
    self_ifid: ClFuncId,
    cl_module: &mut dyn ClModule,
    scratch: &mut CompilerScratch,
) -> bool {
    let mut b = FunctionBuilder::new(&mut scratch.ctx.func, &mut scratch.fb_ctx);
    let live_in = &mut scratch.i32_live_in;
    let target_slot = &mut scratch.i32_target_slot;
    let has_backedge = &mut scratch.i32_has_backedge;
    let entry_consts = &mut scratch.i32_entry_consts;

    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;

    target_slot.clear();
    target_slot.resize(code_len, u32::MAX);
    has_backedge.clear();
    has_backedge.resize(code_len, false);

    let mut target_count = 0u32;
    let mut entry_prefix_end = code_len;
    let mut any_backedge = false;
    let mut all_targets_in_code = true;
    let mut self_call_count = 0usize;
    for (pc, &instr) in proto.code.iter().enumerate() {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            if t < code_len {
                entry_prefix_end = entry_prefix_end.min(t);
                if target_slot[t] == u32::MAX {
                    target_slot[t] = target_count;
                    target_count += 1;
                }
                if t <= pc {
                    has_backedge[t] = true;
                    any_backedge = true;
                }
            } else {
                all_targets_in_code = false;
            }
            entry_prefix_end = entry_prefix_end.min(pc);
        } else if matches!(instr, Instr::Return { .. }) {
            entry_prefix_end = entry_prefix_end.min(pc);
        } else if matches!(instr, Instr::CallKnown { .. }) {
            self_call_count += 1;
        }
    }

    // Identify registers written only once by a `LoadInt` in the unconditionally
    // executed entry prefix; their constant value holds across loop backedges.
    entry_consts.clear();
    if any_backedge {
        entry_consts.resize(num_regs, EntryConst::None);
        for (pc, &instr) in proto.code.iter().enumerate() {
            match instr {
                Instr::LoadInt { dst, imm } if pc < entry_prefix_end => {
                    let slot = &mut entry_consts[dst as usize];
                    *slot = match *slot {
                        EntryConst::None => EntryConst::Const { load_pc: pc, imm },
                        EntryConst::Const { .. } | EntryConst::Invalid => EntryConst::Invalid,
                    };
                }
                Instr::LoadInt { dst, .. }
                | Instr::Move { dst, .. }
                | Instr::ToNumeric { dst, .. }
                | Instr::Add { dst, .. }
                | Instr::AddIntImm { dst, .. }
                | Instr::Sub { dst, .. }
                | Instr::SubIntImm { dst, .. }
                | Instr::Mul { dst, .. }
                | Instr::BitAnd { dst, .. }
                | Instr::BitOr { dst, .. }
                | Instr::BitXor { dst, .. }
                | Instr::Shl { dst, .. }
                | Instr::Shr { dst, .. }
                | Instr::BitNot { dst, .. }
                | Instr::Neg { dst, .. }
                | Instr::CallKnown { dst, .. } => {
                    entry_consts[dst as usize] = EntryConst::Invalid;
                }
                Instr::Inc { reg } | Instr::Dec { reg } => {
                    entry_consts[reg as usize] = EntryConst::Invalid;
                }
                Instr::Jump { .. }
                | Instr::LtJumpFalse { .. }
                | Instr::LeJumpFalse { .. }
                | Instr::LtIntImmJumpFalse { .. }
                | Instr::Return { .. }
                | Instr::Nop => {}
                _ => unreachable!("excluded by is_pure_int_eligible"),
            }
        }
    }

    compute_non_bitwise_live_in(&proto.code, num_regs, live_in);

    let entry_block = b.create_block();
    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let params_slice = b.block_params(entry_block);
    let mut entry_params = [params_slice[0]; MAX_DIRECT_ARITY as usize];
    let arity = proto.arity as usize;
    entry_params[..arity].copy_from_slice(&params_slice[..arity]);
    let remaining = params_slice.get(arity).copied();
    let entry_bounds = [I32Range::TOP; MAX_DIRECT_ARITY as usize];
    let zero_i32 = b.ins().iconst(types::I32, 0);

    let can_inline_self = code_len <= MAX_SELF_INLINE_CODE_LEN
        && !any_backedge
        && all_targets_in_code
        && matches!(self_call_count, 1..=2);
    let tail_loop = if !any_backedge && all_targets_in_code && self_call_count > 0 {
        analyze_tail_loop(&proto.code, target_slot)
    } else {
        None
    };
    let base_guard = if tail_loop.is_some() {
        match_entry_base_case(proto, target_slot)
    } else {
        None
    };

    let mut shared = PureI32Shared {
        proto,
        self_ifid,
        cl_module,
        live_in: live_in.as_slice(),
        target_slot: target_slot.as_slice(),
        has_backedge: has_backedge.as_slice(),
        entry_consts: entry_consts.as_slice(),
        target_count: target_count as usize,
        zero_i32,
        tail_loop,
        base_guard,
        self_ref: None,
        remaining,
        deopt_block: None,
    };
    let mut outer_frame = PureI32Frame {
        pc_blocks: &mut scratch.pc_blocks,
        vars: &mut scratch.vars,
        block_bounds: &mut scratch.i32_block_bounds,
        block_init: &mut scratch.i32_block_init,
        cur_bounds: &mut scratch.i32_cur_bounds,
        taken_bounds: &mut scratch.i32_taken_bounds,
    };
    let inline_scratch =
        (can_inline_self && tail_loop.is_none()).then_some(&mut scratch.i32_inline);

    lower_pure_i32_body(
        &mut b,
        &mut shared,
        &mut outer_frame,
        &entry_params[..proto.arity as usize],
        &entry_bounds[..proto.arity as usize],
        inline_scratch,
        None,
    );

    if let Some(deopt_blk) = shared.deopt_block {
        b.switch_to_block(deopt_blk);
        let sentinel = b.ins().iconst(types::I64, I32_DEOPT_SENTINEL);
        b.ins().return_(&[sentinel]);
    }

    b.seal_all_blocks();
    b.finalize(shared.cl_module.target_config());
    can_inline_self
}

#[cfg(all(test, feature = "jit"))]
pub(crate) fn lower_pure_i32_ir(compiled: &CompiledModule, proto_id: usize) -> String {
    use cranelift_object::{ObjectBuilder, ObjectModule};

    let proto = &compiled.functions[proto_id];
    assert!(is_pure_int_eligible(compiled, proto_id as u32, proto));
    let isa = build_host_isa(true).unwrap();
    let builder =
        ObjectBuilder::new(isa, "ir_test", cranelift_module::default_libcall_names()).unwrap();
    let mut obj = ObjectModule::new(builder);
    let mut sig = obj.make_signature();
    for _ in 0..proto.arity + u16::from(pure_i32_has_self_call(proto)) {
        sig.params.push(AbiParam::new(types::I32));
    }
    sig.returns.push(AbiParam::new(types::I64));
    let ifid = obj.declare_function("twin", Linkage::Local, &sig).unwrap();
    let mut scratch = CompilerScratch::new();
    scratch.ctx.func.signature = sig;
    lower_pure_i32_function(proto, ifid, &mut ModuleBridge(&mut obj), &mut scratch);
    scratch.ctx.func.display().to_string()
}

/// Returns `true` if `proto` contains a backward jump (loop) or self-recursive
/// `CallKnown`, indicating a multi-iteration body whose cold NaN-boxed fallback
/// can be replaced by a lean VM-call wrapper around its unboxed `i32` twin.
fn has_loop_or_self_call(proto_id: u32, proto: &FunctionProto) -> bool {
    proto.code.iter().enumerate().any(|(pc, &instr)| {
        instr_jump_target(instr).is_some_and(|target| target as usize <= pc)
            || matches!(instr, Instr::CallKnown { proto_id: target, .. } if target == proto_id)
    })
}

/// Lowers a lean NaN-boxed wrapper for a looping or self-recursive pure-`i32`
/// function: dispatches directly to its unboxed `i32` twin when all arguments
/// are `i32`, and falls back to the VM interpreter via `sje_rt_call_known` on
/// non-`i32` arguments or arithmetic deoptimization.
#[allow(clippy::too_many_arguments)]
fn lower_pure_i32_wrapper(
    proto_id: u32,
    proto: &FunctionProto,
    i32_twin: I32Twin,
    helpers: &mut HelperTable,
    cl_module: &mut dyn ClModule,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: types::Type,
) -> Result<(), String> {
    let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let twin_ref = cl_module.declare_func_in_func(i32_twin.id, b.func);
    let call_known_id = helpers.get_or_declare(cl_module, Helper::CallKnown)?;
    let call_known = cl_module.declare_func_in_func(call_known_id, b.func);

    let entry_block = b.create_block();
    let fast_call_blk = b.create_block();
    let ret_fast_blk = b.create_block();
    let fallback_blk = b.create_block();
    b.set_cold_block(fallback_blk);

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let params_slice = b.block_params(entry_block);
    let mut entry_params = [params_slice[0]; 2 + MAX_DIRECT_ARITY as usize];
    entry_params[..params_slice.len()].copy_from_slice(params_slice);
    let ctx_val = entry_params[0];

    // A self-call by name inside the twin runs the twin again, which is right only while
    // the global binding still holds this function. The VM re-checks it at each call.
    if pure_i32_has_self_call(proto) {
        let known_bound_id = helpers.get_or_declare(cl_module, Helper::KnownBound)?;
        let known_bound = cl_module.declare_func_in_func(known_bound_id, b.func);
        let args_blk = b.create_block();
        emit_known_bound_guard(
            &mut b,
            known_bound,
            ctx_val,
            ptr_ty,
            proto_id,
            args_blk,
            fallback_blk,
        );
        b.switch_to_block(args_blk);
    }
    let mut all_int = emit_is_i32(&mut b, entry_params[2]);
    for i in 1..proto.arity as usize {
        let ok = emit_is_i32(&mut b, entry_params[2 + i]);
        all_int = b.ins().band(all_int, ok);
    }
    b.ins().brif(all_int, fast_call_blk, &[], fallback_blk, &[]);

    b.switch_to_block(fast_call_blk);
    if i32_twin.guard_push {
        let guard_id = helpers.get_or_declare(cl_module, Helper::ArrayPushIntact)?;
        let guard = cl_module.declare_func_in_func(guard_id, b.func);
        let call = b.ins().call(guard, &[ctx_val]);
        let intact = b.inst_results(call)[0];
        let push_blk = b.create_block();
        b.ins().brif(intact, push_blk, &[], fallback_blk, &[]);
        b.switch_to_block(push_blk);
    }
    let mut i32_args = [ctx_val; MAX_DIRECT_ARITY as usize];
    for i in 0..proto.arity as usize {
        i32_args[i] = b.ins().ireduce(types::I32, entry_params[2 + i]);
    }
    let raw = i32_twin.call(&mut b, twin_ref, &i32_args[..proto.arity as usize]);
    let is_deopt = b.ins().icmp_imm_s(IntCC::SignedLessThan, raw, 0);
    b.ins().brif(is_deopt, fallback_blk, &[], ret_fast_blk, &[]);

    b.switch_to_block(ret_fast_blk);
    let boxed = b.ins().bor_imm_s(raw, INT_TAG as i64);
    b.ins().return_(&[boxed]);

    // Cold VM fallback: pure-i32 functions never read `this` and callers
    // already root arguments, so no RootFrame is needed here.
    b.switch_to_block(fallback_blk);
    let args_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        u32::from(proto.arity) * 8,
        3,
    ));
    for i in 0..proto.arity as usize {
        b.ins()
            .stack_store(ptr_ty, entry_params[2 + i], args_slot, (i as i32) * 8);
    }
    let args_ptr = b.ins().stack_addr(ptr_ty, args_slot, 0);
    let pid = b.ins().iconst(types::I32, proto_id as i64);
    let cnt = b.ins().iconst(types::I32, proto.arity as i64);
    let call = b.ins().call(call_known, &[ctx_val, pid, args_ptr, cnt]);
    let res = b.inst_results(call)[0];
    b.ins().return_(&[res]);

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
    Ok(())
}

/// Lowers a lean NaN-boxed wrapper for a pure-`f64` looping function:
/// dispatches directly to its unboxed `f64` twin when all arguments are
/// numeric (or unconditionally when `arity == 0`), and falls back to the VM
/// interpreter via `sje_rt_call_known` on non-numeric arguments.
#[allow(clippy::too_many_arguments)]
fn lower_pure_f64_wrapper(
    proto_id: u32,
    proto: &FunctionProto,
    f64_twin: ClFuncId,
    helpers: &mut HelperTable,
    cl_module: &mut dyn ClModule,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: types::Type,
) -> Result<(), String> {
    let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let twin_ref = cl_module.declare_func_in_func(f64_twin, b.func);

    // A 0-arity `f64` twin never deopts and needs no argument type guard, so
    // no VM fallback is needed.
    if proto.arity == 0 {
        let entry_block = b.create_block();
        b.append_block_params_for_function_params(entry_block);
        b.switch_to_block(entry_block);
        let call = b.ins().call(twin_ref, &[]);
        let res_f64 = b.inst_results(call)[0];
        let boxed = emit_box_number(&mut b, res_f64);
        b.ins().return_(&[boxed]);
        b.seal_all_blocks();
        b.finalize(cl_module.target_config());
        return Ok(());
    }

    let call_known_id = helpers.get_or_declare(cl_module, Helper::CallKnown)?;
    let call_known = cl_module.declare_func_in_func(call_known_id, b.func);

    let entry_block = b.create_block();
    let fast_call_blk = b.create_block();
    let fallback_blk = b.create_block();
    b.set_cold_block(fallback_blk);

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let params_slice = b.block_params(entry_block);
    let mut entry_params = [params_slice[0]; 2 + MAX_DIRECT_ARITY as usize];
    entry_params[..params_slice.len()].copy_from_slice(params_slice);
    let ctx_val = entry_params[0];

    let mut all_num = emit_is_number(&mut b, entry_params[2]);
    for i in 1..proto.arity as usize {
        let ok = emit_is_number(&mut b, entry_params[2 + i]);
        all_num = b.ins().band(all_num, ok);
    }
    b.ins().brif(all_num, fast_call_blk, &[], fallback_blk, &[]);

    b.switch_to_block(fast_call_blk);
    let mut f64_args = [ctx_val; MAX_DIRECT_ARITY as usize];
    for i in 0..proto.arity as usize {
        f64_args[i] = emit_number_to_f64(&mut b, entry_params[2 + i]);
    }
    let call = b.ins().call(twin_ref, &f64_args[..proto.arity as usize]);
    let res_f64 = b.inst_results(call)[0];
    let boxed = emit_box_number(&mut b, res_f64);
    b.ins().return_(&[boxed]);

    // Cold VM fallback: pure-f64 functions never read `this` and callers
    // already root arguments, so no RootFrame is needed here.
    b.switch_to_block(fallback_blk);
    let args_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        u32::from(proto.arity) * 8,
        3,
    ));
    for i in 0..proto.arity as usize {
        b.ins()
            .stack_store(ptr_ty, entry_params[2 + i], args_slot, (i as i32) * 8);
    }
    let args_ptr = b.ins().stack_addr(ptr_ty, args_slot, 0);
    let pid = b.ins().iconst(types::I32, proto_id as i64);
    let cnt = b.ins().iconst(types::I32, proto.arity as i64);
    let call = b.ins().call(call_known, &[ctx_val, pid, args_ptr, cnt]);
    let res = b.inst_results(call)[0];
    b.ins().return_(&[res]);

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
    Ok(())
}

/// Lowers a pure numeric/boolean looping function into raw unboxed `f64`/`i8`
/// Cranelift SSA with zero NaN-boxing, zero tag checks, and zero deopt blocks.
fn lower_pure_f64_function(
    compiled: &CompiledModule,
    proto: &FunctionProto,
    plan: &PureF64Plan,
    cl_module: &dyn ClModule,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
) {
    let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);

    let entry_block = b.create_block();
    let mut pc_blocks: Vec<Option<Block>> = vec![None; proto.code.len()];
    for (pc, state) in plan.entry_states.iter().enumerate() {
        if state.is_some() {
            pc_blocks[pc] = Some(b.create_block());
        }
    }

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let zero_f64 = b.ins().f64const(0.0);
    let zero_i8 = b.ins().iconst(types::I8, 0);
    let mut entry_params = [zero_f64; MAX_DIRECT_ARITY as usize];
    if proto.arity > 0 {
        let params_slice = b.block_params(entry_block);
        entry_params[..params_slice.len()].copy_from_slice(params_slice);
    }

    let num_regs = proto.num_regs as usize;
    let arity = proto.arity as usize;
    let mut f64_vars: Vec<Option<Variable>> = Vec::with_capacity(num_regs);
    let mut bool_vars: Vec<Option<Variable>> = Vec::with_capacity(num_regs);
    for r in 0..num_regs {
        let fv = if plan.reg_uses_f64[r] {
            let var = b.declare_var(types::F64);
            let init = if r < arity { entry_params[r] } else { zero_f64 };
            b.def_var(var, init);
            Some(var)
        } else {
            None
        };
        f64_vars.push(fv);

        let bv = if plan.reg_uses_bool[r] {
            let var = b.declare_var(types::I8);
            b.def_var(var, zero_i8);
            Some(var)
        } else {
            None
        };
        bool_vars.push(bv);
    }
    b.ins().jump(pc_blocks[0].unwrap(), &[]);

    for start_pc in 0..proto.code.len() {
        let Some(ref entry_state) = plan.entry_states[start_pc] else {
            continue;
        };
        b.switch_to_block(pc_blocks[start_pc].unwrap());
        let mut state = entry_state.clone();
        let mut pc = start_pc;

        loop {
            if pc > start_pc && plan.is_target[pc] {
                b.ins().jump(pc_blocks[pc].unwrap(), &[]);
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { dst, imm } => {
                    let v = b.ins().f64const(f64::from(imm));
                    b.def_var(f64_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::LoadConst { dst, idx } => match compiled.constants[idx as usize] {
                    ConstValue::Int(i) => {
                        let v = b.ins().f64const(f64::from(i));
                        b.def_var(f64_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::F64;
                    }
                    ConstValue::Float(f) => {
                        let v = b.ins().f64const(f);
                        b.def_var(f64_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::F64;
                    }
                    ConstValue::Bool(val) => {
                        let v = b.ins().iconst(types::I8, i64::from(val));
                        b.def_var(bool_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::Bool;
                    }
                    _ => unreachable!("excluded by analyze_pure_f64_body"),
                },
                Instr::LoadTrue { dst } => {
                    let v = b.ins().iconst(types::I8, 1);
                    b.def_var(bool_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::LoadFalse { dst } => {
                    let v = b.ins().iconst(types::I8, 0);
                    b.def_var(bool_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::ToNumeric { dst, src } => {
                    let v = b.use_var(f64_vars[src as usize].unwrap());
                    b.def_var(f64_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::Move { dst, src } => match state[src as usize] {
                    PureF64RegTy::F64 => {
                        let v = b.use_var(f64_vars[src as usize].unwrap());
                        b.def_var(f64_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::F64;
                    }
                    PureF64RegTy::Bool => {
                        let v = b.use_var(bool_vars[src as usize].unwrap());
                        b.def_var(bool_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::Bool;
                    }
                    PureF64RegTy::Invalid => unreachable!("excluded by analyze_pure_f64_body"),
                },
                Instr::Add { dst, lhs, rhs } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let r = b.ins().fadd(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::Sub { dst, lhs, rhs } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let r = b.ins().fsub(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::Mul { dst, lhs, rhs } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let r = b.ins().fmul(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::Div { dst, lhs, rhs } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let r = b.ins().fdiv(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::AddIntImm { dst, lhs, imm } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.ins().f64const(f64::from(imm));
                    let r = b.ins().fadd(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::SubIntImm { dst, lhs, imm } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.ins().f64const(f64::from(imm));
                    let r = b.ins().fsub(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::Inc { reg } => {
                    let a = b.use_var(f64_vars[reg as usize].unwrap());
                    let one = b.ins().f64const(1.0);
                    let r = b.ins().fadd(a, one);
                    b.def_var(f64_vars[reg as usize].unwrap(), r);
                    state[reg as usize] = PureF64RegTy::F64;
                }
                Instr::Dec { reg } => {
                    let a = b.use_var(f64_vars[reg as usize].unwrap());
                    let one = b.ins().f64const(1.0);
                    let r = b.ins().fsub(a, one);
                    b.def_var(f64_vars[reg as usize].unwrap(), r);
                    state[reg as usize] = PureF64RegTy::F64;
                }
                Instr::Neg { dst, src } => {
                    let a = b.use_var(f64_vars[src as usize].unwrap());
                    let r = b.ins().fneg(a);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                }
                Instr::Not { dst, src } => {
                    let r = match state[src as usize] {
                        PureF64RegTy::Bool => {
                            let v = b.use_var(bool_vars[src as usize].unwrap());
                            b.ins().icmp_imm_s(IntCC::Equal, v, 0)
                        }
                        PureF64RegTy::F64 => {
                            let v = b.use_var(f64_vars[src as usize].unwrap());
                            let zero = b.ins().f64const(0.0);
                            b.ins().fcmp(FloatCC::UnorderedOrEqual, v, zero)
                        }
                        PureF64RegTy::Invalid => unreachable!("excluded by analyze_pure_f64_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::Lt { dst, lhs, rhs } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let r = b.ins().fcmp(FloatCC::LessThan, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::Le { dst, lhs, rhs } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let r = b.ins().fcmp(FloatCC::LessThanOrEqual, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::Gt { dst, lhs, rhs } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let r = b.ins().fcmp(FloatCC::GreaterThan, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::Ge { dst, lhs, rhs } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let r = b.ins().fcmp(FloatCC::GreaterThanOrEqual, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::StrictEq { dst, lhs, rhs } => {
                    let r = match (state[lhs as usize], state[rhs as usize]) {
                        (PureF64RegTy::F64, PureF64RegTy::F64) => {
                            let a = b.use_var(f64_vars[lhs as usize].unwrap());
                            let c = b.use_var(f64_vars[rhs as usize].unwrap());
                            b.ins().fcmp(FloatCC::Equal, a, c)
                        }
                        (PureF64RegTy::Bool, PureF64RegTy::Bool) => {
                            let a = b.use_var(bool_vars[lhs as usize].unwrap());
                            let c = b.use_var(bool_vars[rhs as usize].unwrap());
                            b.ins().icmp(IntCC::Equal, a, c)
                        }
                        (PureF64RegTy::F64, PureF64RegTy::Bool)
                        | (PureF64RegTy::Bool, PureF64RegTy::F64) => b.ins().iconst(types::I8, 0),
                        _ => unreachable!("excluded by analyze_pure_f64_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::StrictNe { dst, lhs, rhs } => {
                    let r = match (state[lhs as usize], state[rhs as usize]) {
                        (PureF64RegTy::F64, PureF64RegTy::F64) => {
                            let a = b.use_var(f64_vars[lhs as usize].unwrap());
                            let c = b.use_var(f64_vars[rhs as usize].unwrap());
                            b.ins().fcmp(FloatCC::NotEqual, a, c)
                        }
                        (PureF64RegTy::Bool, PureF64RegTy::Bool) => {
                            let a = b.use_var(bool_vars[lhs as usize].unwrap());
                            let c = b.use_var(bool_vars[rhs as usize].unwrap());
                            b.ins().icmp(IntCC::NotEqual, a, c)
                        }
                        (PureF64RegTy::F64, PureF64RegTy::Bool)
                        | (PureF64RegTy::Bool, PureF64RegTy::F64) => b.ins().iconst(types::I8, 1),
                        _ => unreachable!("excluded by analyze_pure_f64_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                }
                Instr::Jump { target } => {
                    b.ins().jump(pc_blocks[target as usize].unwrap(), &[]);
                    break;
                }
                Instr::JumpIfFalse { cond, target } => {
                    let truthy = match state[cond as usize] {
                        PureF64RegTy::Bool => b.use_var(bool_vars[cond as usize].unwrap()),
                        PureF64RegTy::F64 => {
                            let v = b.use_var(f64_vars[cond as usize].unwrap());
                            let zero = b.ins().f64const(0.0);
                            b.ins().fcmp(FloatCC::OrderedNotEqual, v, zero)
                        }
                        PureF64RegTy::Invalid => unreachable!("excluded by analyze_pure_f64_body"),
                    };
                    let tgt = pc_blocks[target as usize].unwrap();
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        b.ins()
                            .brif(truthy, pc_blocks[next_pc].unwrap(), &[], tgt, &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(truthy, fall, &[], tgt, &[]);
                    b.switch_to_block(fall);
                }
                Instr::JumpIfTrue { cond, target } => {
                    let truthy = match state[cond as usize] {
                        PureF64RegTy::Bool => b.use_var(bool_vars[cond as usize].unwrap()),
                        PureF64RegTy::F64 => {
                            let v = b.use_var(f64_vars[cond as usize].unwrap());
                            let zero = b.ins().f64const(0.0);
                            b.ins().fcmp(FloatCC::OrderedNotEqual, v, zero)
                        }
                        PureF64RegTy::Invalid => unreachable!("excluded by analyze_pure_f64_body"),
                    };
                    let tgt = pc_blocks[target as usize].unwrap();
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        b.ins()
                            .brif(truthy, tgt, &[], pc_blocks[next_pc].unwrap(), &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(truthy, tgt, &[], fall, &[]);
                    b.switch_to_block(fall);
                }
                Instr::LtJumpFalse { lhs, rhs, target } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let cond = b.ins().fcmp(FloatCC::LessThan, a, c);
                    let tgt = pc_blocks[target as usize].unwrap();
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        b.ins()
                            .brif(cond, pc_blocks[next_pc].unwrap(), &[], tgt, &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(cond, fall, &[], tgt, &[]);
                    b.switch_to_block(fall);
                }
                Instr::LeJumpFalse { lhs, rhs, target } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.use_var(f64_vars[rhs as usize].unwrap());
                    let cond = b.ins().fcmp(FloatCC::LessThanOrEqual, a, c);
                    let tgt = pc_blocks[target as usize].unwrap();
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        b.ins()
                            .brif(cond, pc_blocks[next_pc].unwrap(), &[], tgt, &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(cond, fall, &[], tgt, &[]);
                    b.switch_to_block(fall);
                }
                Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                    let a = b.use_var(f64_vars[lhs as usize].unwrap());
                    let c = b.ins().f64const(f64::from(imm));
                    let cond = b.ins().fcmp(FloatCC::LessThan, a, c);
                    let tgt = pc_blocks[target as usize].unwrap();
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        b.ins()
                            .brif(cond, pc_blocks[next_pc].unwrap(), &[], tgt, &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(cond, fall, &[], tgt, &[]);
                    b.switch_to_block(fall);
                }
                Instr::Return { val } => {
                    let v = b.use_var(f64_vars[val as usize].unwrap());
                    b.ins().return_(&[v]);
                    break;
                }
                Instr::Nop => {}
                _ => unreachable!("excluded by analyze_pure_f64_body"),
            }
            pc += 1;
        }
    }

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
}

#[inline]
fn i32_clamped_range(lo: i64, hi: i64) -> I32Range {
    let min = lo.max(i64::from(i32::MIN));
    let max = hi.min(i64::from(i32::MAX));
    if min <= max {
        I32Range {
            min: min as i32,
            max: max as i32,
        }
    } else {
        I32Range::TOP
    }
}

fn i32_array_written_reg(instr: Instr) -> Option<u16> {
    match instr {
        Instr::LoadInt { dst, .. }
        | Instr::LoadConst { dst, .. }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst }
        | Instr::NewArray { dst, .. }
        | Instr::ToNumeric { dst, .. }
        | Instr::Move { dst, .. }
        | Instr::Add { dst, .. }
        | Instr::AddIntImm { dst, .. }
        | Instr::Sub { dst, .. }
        | Instr::SubIntImm { dst, .. }
        | Instr::Mul { dst, .. }
        | Instr::Rem { dst, .. }
        | Instr::BitAnd { dst, .. }
        | Instr::BitOr { dst, .. }
        | Instr::BitXor { dst, .. }
        | Instr::Shl { dst, .. }
        | Instr::Shr { dst, .. }
        | Instr::BitNot { dst, .. }
        | Instr::Neg { dst, .. }
        | Instr::Not { dst, .. }
        | Instr::Lt { dst, .. }
        | Instr::Le { dst, .. }
        | Instr::Gt { dst, .. }
        | Instr::Ge { dst, .. }
        | Instr::StrictEq { dst, .. }
        | Instr::StrictNe { dst, .. }
        | Instr::GetProp { dst, .. }
        | Instr::CallMethod { dst, .. }
        | Instr::GetElem { dst, .. } => Some(dst),
        Instr::Inc { reg } | Instr::Dec { reg } => Some(reg),
        Instr::SetElem { .. }
        | Instr::ToElemKey { .. }
        | Instr::Jump { .. }
        | Instr::JumpIfFalse { .. }
        | Instr::JumpIfTrue { .. }
        | Instr::LtJumpFalse { .. }
        | Instr::LeJumpFalse { .. }
        | Instr::LtIntImmJumpFalse { .. }
        | Instr::Return { .. }
        | Instr::Nop => None,
        _ => unreachable!("excluded by analyze_i32_array_body"),
    }
}

#[derive(Clone, Copy)]
enum CountedLoopLimit {
    /// Loop-invariant `i32` register (`iv < reg` or `iv <= reg`).
    Reg(u16),
    /// Signed 32-bit constant (`iv < imm`).
    Const(i32),
    /// Loop-invariant `arr.length` loaded by `GetProp` at `header_pc`.
    ArrLen { reg: u16, slot: u8 },
}

#[derive(Clone, Copy)]
enum CountedLoopStep {
    /// Non-negative constant step (`Inc` -> `1`, `AddIntImm` -> `imm`).
    Const(i32),
    /// Loop-invariant `i32` register (`Add { dst: iv, lhs: iv, rhs: reg }`).
    Reg(u16),
}

#[derive(Clone, Copy)]
struct BulkPushFill {
    push_pc: usize,
    arr_slot: u8,
    val_reg: u16,
    dst_reg: u16,
    add_pc: usize,
    step_pc: usize,
    step_tmp: Option<u16>,
}

struct CountedLoop {
    header_pc: usize,
    body_pc: usize,
    backedge_pc: usize,
    exit_pc: usize,
    iv: u16,
    limit: CountedLoopLimit,
    inclusive: bool,
    step: CountedLoopStep,
    /// Bitmask of local array slots pushed inside `[header_pc..=backedge_pc]`.
    pushed_slots_mask: u8,
    /// Bitmask of local array slots read or written by `GetElem`/`SetElem`
    /// inside `[header_pc..=backedge_pc]`.
    accessed_slots_mask: u8,
    /// Bitmask of local array slots indexed by `iv` inside `(cmp_pc..step_pc)`
    /// and never pushed inside `[header_pc..=backedge_pc]`.
    guarded_arrays_mask: u8,
    /// Subset of `guarded_arrays_mask` still requiring a preheader length guard.
    oob_check_mask: u8,
    /// Present when the entire loop body only pushes a loop-invariant value
    /// into one local array on every iteration.
    bulk_push: Option<BulkPushFill>,
    /// Registers written anywhere inside `[header_pc..=backedge_pc]`.
    written_regs: SmallBitSet,
    /// Rotated body block created when lowering `header_pc`.
    body_block: Option<Block>,
}

/// Reusable lowering buffers for `lower_i32_array_function`.
#[derive(Default)]
struct I32ArrayScratch {
    loops: Vec<CountedLoop>,
    header_loop: Vec<u32>,
    backedge_loop: Vec<u32>,
    unchecked_step: Vec<bool>,
    unchecked_elem: Vec<bool>,
    iv_aliases: SmallBitSet,
    elem_pcs: Vec<usize>,
    state: Vec<I32ArrRegTy>,
    i32_vars: Vec<Option<Variable>>,
    bool_vars: Vec<Option<Variable>>,
}

impl I32ArrayScratch {
    fn clear(&mut self) {
        self.loops.clear();
        self.header_loop.clear();
        self.backedge_loop.clear();
        self.unchecked_step.clear();
        self.unchecked_elem.clear();
        self.elem_pcs.clear();
        self.state.clear();
        self.i32_vars.clear();
        self.bool_vars.clear();
    }
}

/// Detects simple monotonically increasing counted loops inside an
/// `i32`-array twin so their array bounds checks and induction-variable
/// overflow checks can be hoisted into a speculative preheader guard.
fn analyze_i32_array_counted_loops(
    proto: &FunctionProto,
    plan: &I32ArrayPlan,
    arr_scratch: &mut I32ArrayScratch,
) {
    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;
    arr_scratch.loops.clear();
    arr_scratch.header_loop.clear();
    arr_scratch.header_loop.resize(code_len, u32::MAX);
    arr_scratch.backedge_loop.clear();
    arr_scratch.backedge_loop.resize(code_len, u32::MAX);
    arr_scratch.unchecked_step.clear();
    arr_scratch.unchecked_step.resize(code_len, false);
    arr_scratch.unchecked_elem.clear();
    arr_scratch.unchecked_elem.resize(code_len, false);
    arr_scratch.iv_aliases.clear_and_resize(num_regs);

    for (backedge_pc, &instr) in proto.code.iter().enumerate() {
        let Instr::Jump { target } = instr else {
            continue;
        };
        let header_pc = target as usize;
        if header_pc >= backedge_pc {
            continue;
        }
        let hdr_slot = plan.target_slot[header_pc];
        if hdr_slot == u32::MAX || !plan.state_init.get(hdr_slot as usize) {
            continue;
        }

        // Require a single-entry loop with `backedge_pc` as the unique backedge
        // to `header_pc` and no side entries into `(header_pc..=backedge_pc]`.
        let mut valid_cfg = true;
        for (pc, &ins) in proto.code.iter().enumerate() {
            if let Some(t) = instr_jump_target(ins) {
                let t = t as usize;
                if t == header_pc && pc >= header_pc && pc != backedge_pc {
                    valid_cfg = false;
                    break;
                }
                if (pc < header_pc || pc > backedge_pc) && t > header_pc && t <= backedge_pc {
                    valid_cfg = false;
                    break;
                }
            }
        }
        if !valid_cfg {
            continue;
        }

        let (cmp_pc, iv, limit, inclusive, exit_pc) = match proto.code[header_pc] {
            Instr::LtJumpFalse { lhs, rhs, target } => (
                header_pc,
                lhs,
                CountedLoopLimit::Reg(rhs),
                false,
                target as usize,
            ),
            Instr::LeJumpFalse { lhs, rhs, target } => (
                header_pc,
                lhs,
                CountedLoopLimit::Reg(rhs),
                true,
                target as usize,
            ),
            Instr::LtIntImmJumpFalse { lhs, imm, target } => (
                header_pc,
                lhs,
                CountedLoopLimit::Const(i32::from(imm)),
                false,
                target as usize,
            ),
            Instr::GetProp { dst: len_reg, .. }
                if header_pc + 2 <= backedge_pc
                    && plan.obj_arr_slot[header_pc] != u8::MAX
                    && plan.target_slot[header_pc + 1] == u32::MAX =>
            {
                let slot = plan.obj_arr_slot[header_pc];
                match proto.code[header_pc + 1] {
                    Instr::LtJumpFalse { lhs, rhs, target } if rhs == len_reg && lhs != len_reg => {
                        (
                            header_pc + 1,
                            lhs,
                            CountedLoopLimit::ArrLen { reg: len_reg, slot },
                            false,
                            target as usize,
                        )
                    }
                    Instr::LeJumpFalse { lhs, rhs, target } if rhs == len_reg && lhs != len_reg => {
                        (
                            header_pc + 1,
                            lhs,
                            CountedLoopLimit::ArrLen { reg: len_reg, slot },
                            true,
                            target as usize,
                        )
                    }
                    _ => continue,
                }
            }
            _ => continue,
        };

        let body_pc = cmp_pc + 1;
        if body_pc >= backedge_pc || plan.target_slot[body_pc] != u32::MAX || exit_pc <= backedge_pc
        {
            continue;
        }
        let exit_slot = plan.target_slot[exit_pc];
        if exit_slot == u32::MAX || !plan.state_init.get(exit_slot as usize) {
            continue;
        }

        let mut written_regs = SmallBitSet::default();
        written_regs.clear_and_resize(num_regs);
        let mut pushed_slots_mask = 0u8;
        let mut accessed_slots_mask = 0u8;
        let mut step_pc_opt: Option<usize> = None;
        let mut multi_iv_write = false;
        let mut arrlen_reg_rewritten = false;

        for pc in header_pc..=backedge_pc {
            let ins = proto.code[pc];
            if let Some(dst) = i32_array_written_reg(ins) {
                written_regs.set(dst as usize);
                if dst == iv {
                    if step_pc_opt.is_none() {
                        step_pc_opt = Some(pc);
                    } else {
                        multi_iv_write = true;
                        break;
                    }
                }
                if let CountedLoopLimit::ArrLen { reg, .. } = limit
                    && pc > header_pc
                    && dst == reg
                {
                    arrlen_reg_rewritten = true;
                    break;
                }
            }
            if matches!(ins, Instr::CallMethod { .. }) {
                let slot = plan.obj_arr_slot[pc];
                if slot != u8::MAX {
                    pushed_slots_mask |= 1u8 << slot;
                }
            } else if matches!(ins, Instr::GetElem { .. } | Instr::SetElem { .. }) {
                let slot = plan.obj_arr_slot[pc];
                if slot != u8::MAX {
                    accessed_slots_mask |= 1u8 << slot;
                }
            }
        }
        if multi_iv_write || arrlen_reg_rewritten {
            continue;
        }
        let Some(step_pc) = step_pc_opt else {
            continue;
        };
        if step_pc <= cmp_pc || step_pc >= backedge_pc {
            continue;
        }

        // Verify limit is loop-invariant.
        let limit_invariant = match limit {
            CountedLoopLimit::Reg(r) => !written_regs.get(r as usize),
            CountedLoopLimit::Const(_) => true,
            CountedLoopLimit::ArrLen { slot, .. } => (pushed_slots_mask & (1u8 << slot)) == 0,
        };
        if !limit_invariant {
            continue;
        }

        // Match monotonically non-decreasing IV step with loop-invariant step value.
        // Supports both direct updates (`Inc`, `AddIntImm`, `Add` writing `iv`)
        // and the 2-instruction `Add`/`AddIntImm { dst: tmp, .. }; Move { dst: iv, src: tmp }`
        // sequence emitted for compound assignments like `j += i`.
        let (add_pc, step) = match proto.code[step_pc] {
            Instr::Inc { reg } if reg == iv => (step_pc, CountedLoopStep::Const(1)),
            Instr::AddIntImm { dst, lhs, imm } if dst == iv && lhs == iv && imm >= 0 => {
                (step_pc, CountedLoopStep::Const(i32::from(imm)))
            }
            Instr::Add { dst, lhs, rhs }
                if dst == iv && lhs == iv && !written_regs.get(rhs as usize) =>
            {
                (step_pc, CountedLoopStep::Reg(rhs))
            }
            Instr::Add { dst, lhs, rhs }
                if dst == iv && rhs == iv && !written_regs.get(lhs as usize) =>
            {
                (step_pc, CountedLoopStep::Reg(lhs))
            }
            Instr::Move { dst, src: tmp }
                if dst == iv
                    && tmp != iv
                    && step_pc > cmp_pc + 1
                    && plan.target_slot[step_pc] == u32::MAX =>
            {
                let prev_pc = step_pc - 1;
                match proto.code[prev_pc] {
                    Instr::AddIntImm { dst: d, lhs, imm } if d == tmp && lhs == iv && imm >= 0 => {
                        (prev_pc, CountedLoopStep::Const(i32::from(imm)))
                    }
                    Instr::Add { dst: d, lhs, rhs }
                        if d == tmp && lhs == iv && !written_regs.get(rhs as usize) =>
                    {
                        (prev_pc, CountedLoopStep::Reg(rhs))
                    }
                    Instr::Add { dst: d, lhs, rhs }
                        if d == tmp && rhs == iv && !written_regs.get(lhs as usize) =>
                    {
                        (prev_pc, CountedLoopStep::Reg(lhs))
                    }
                    _ => continue,
                }
            }
            _ => continue,
        };

        // Ensure the step executes at most once per iteration and no path from
        // `>= add_pc` jumps back to `<= step_pc` without passing `backedge_pc`.
        let mut step_reentered = false;
        for &ins in &proto.code[add_pc..backedge_pc] {
            if let Some(t) = instr_jump_target(ins)
                && (t as usize) <= step_pc
            {
                step_reentered = true;
                break;
            }
        }
        if step_reentered {
            continue;
        }

        // Track block-local register copies of `iv` (`Move`/`ToNumeric`) so
        // `Move { dst: key, src: iv }; GetElem/SetElem { key }` is recognized.
        arr_scratch.iv_aliases.fill_false();
        arr_scratch.iv_aliases.set(iv as usize);
        let mut guarded_arrays_mask = 0u8;
        arr_scratch.elem_pcs.clear();
        for pc in body_pc..step_pc {
            if plan.target_slot[pc] != u32::MAX {
                arr_scratch.iv_aliases.fill_false();
                arr_scratch.iv_aliases.set(iv as usize);
            }
            let ins = proto.code[pc];
            match ins {
                Instr::GetElem { key, .. } | Instr::SetElem { key, .. }
                    if arr_scratch.iv_aliases.get(key as usize) =>
                {
                    let slot = plan.obj_arr_slot[pc];
                    if slot != u8::MAX && (pushed_slots_mask & (1u8 << slot)) == 0 {
                        guarded_arrays_mask |= 1u8 << slot;
                        arr_scratch.elem_pcs.push(pc);
                    }
                }
                _ => {}
            }
            match ins {
                Instr::Move { dst, src } | Instr::ToNumeric { dst, src } => {
                    let is_alias = arr_scratch.iv_aliases.get(src as usize);
                    arr_scratch.iv_aliases.assign(dst as usize, is_alias);
                }
                other => {
                    if let Some(dst) = i32_array_written_reg(other) {
                        arr_scratch.iv_aliases.unset(dst as usize);
                    }
                }
            }
        }

        let mut bulk_push: Option<BulkPushFill> = None;
        if let CountedLoopStep::Const(step_c) = step
            && step_c >= 1
        {
            let single_block = plan.target_slot[(header_pc + 1)..=backedge_pc]
                .iter()
                .all(|&slot| slot == u32::MAX);
            if single_block {
                let step_tmp = if add_pc != step_pc {
                    match proto.code[step_pc] {
                        Instr::Move { src, .. } => Some(src),
                        _ => None,
                    }
                } else {
                    None
                };
                // Reuse `iv_aliases` to track registers whose values are loop-invariant.
                arr_scratch.iv_aliases.fill_false();
                for r in 0..num_regs {
                    if !written_regs.get(r) {
                        arr_scratch.iv_aliases.set(r);
                    }
                }
                let mut ok = true;
                let mut push_info: Option<(usize, u8, u16, u16)> = None;
                for pc in body_pc..backedge_pc {
                    if pc == add_pc {
                        if let Some(tmp) = step_tmp {
                            arr_scratch.iv_aliases.unset(tmp as usize);
                        }
                        continue;
                    }
                    if pc == step_pc {
                        continue;
                    }
                    match proto.code[pc] {
                        Instr::Nop => {}
                        Instr::LoadTrue { dst }
                        | Instr::LoadFalse { dst }
                        | Instr::LoadInt { dst, .. }
                        | Instr::LoadConst { dst, .. } => {
                            if dst == iv {
                                ok = false;
                                break;
                            }
                            arr_scratch.iv_aliases.set(dst as usize);
                        }
                        Instr::Move { dst, src } | Instr::ToNumeric { dst, src } => {
                            if dst == iv || !arr_scratch.iv_aliases.get(src as usize) {
                                ok = false;
                                break;
                            }
                            arr_scratch.iv_aliases.set(dst as usize);
                        }
                        Instr::CallMethod {
                            dst,
                            args_start,
                            argc: 1,
                            ..
                        } => {
                            let arr_s = plan.obj_arr_slot[pc];
                            if push_info.is_some()
                                || arr_s == u8::MAX
                                || plan.elem_kinds[arr_s as usize] == LocalElemKind::Unknown
                                || !arr_scratch.iv_aliases.get(args_start as usize)
                            {
                                ok = false;
                                break;
                            }
                            push_info = Some((pc, arr_s, args_start, dst));
                            arr_scratch.iv_aliases.unset(dst as usize);
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && let Some((push_pc, arr_slot, val_reg, dst_reg)) = push_info {
                    bulk_push = Some(BulkPushFill {
                        push_pc,
                        arr_slot,
                        val_reg,
                        dst_reg,
                        add_pc,
                        step_pc,
                        step_tmp,
                    });
                }
            }
        }

        // Skip loops where neither array bounds, `arr.length` header reload,
        // bulk push-fill, nor IV overflow checks benefit from hoisting
        // (`iv < limit` with `step = 1` is already proven non-overflowing by `I32Range`).
        if bulk_push.is_none()
            && guarded_arrays_mask == 0
            && !matches!(limit, CountedLoopLimit::ArrLen { .. })
            && !inclusive
            && matches!(step, CountedLoopStep::Const(1))
        {
            continue;
        }

        let oob_check_mask = if let CountedLoopLimit::ArrLen { slot: len_slot, .. } = limit
            && !inclusive
        {
            guarded_arrays_mask & !(1u8 << len_slot)
        } else {
            guarded_arrays_mask
        };

        let loop_idx = arr_scratch.loops.len() as u32;
        arr_scratch.header_loop[header_pc] = loop_idx;
        arr_scratch.backedge_loop[backedge_pc] = loop_idx;
        arr_scratch.unchecked_step[add_pc] = true;
        for &epc in &arr_scratch.elem_pcs {
            arr_scratch.unchecked_elem[epc] = true;
        }
        arr_scratch.loops.push(CountedLoop {
            header_pc,
            body_pc,
            backedge_pc,
            exit_pc,
            iv,
            limit,
            inclusive,
            step,
            pushed_slots_mask,
            accessed_slots_mask,
            guarded_arrays_mask,
            oob_check_mask,
            bulk_push,
            written_regs,
            body_block: None,
        });
    }

    // Elide inner-loop OOB guards already implied by a strictly enclosing
    // counted loop whose invariant limit bounds the same unpushed array slot.
    let n_loops = arr_scratch.loops.len();
    for i in 0..n_loops {
        if arr_scratch.loops[i].oob_check_mask == 0 {
            continue;
        }
        let inner_hdr = arr_scratch.loops[i].header_pc;
        let inner_back = arr_scratch.loops[i].backedge_pc;
        let inner_limit = arr_scratch.loops[i].limit;
        let inner_inc = arr_scratch.loops[i].inclusive;
        let mut covered = 0u8;
        for (j, outer) in arr_scratch.loops.iter().enumerate() {
            if i == j {
                continue;
            }
            if outer.guarded_arrays_mask == 0
                || outer.body_pc > inner_hdr
                || inner_back >= outer.backedge_pc
            {
                continue;
            }
            let outer_implies_inner = match (outer.limit, inner_limit) {
                (CountedLoopLimit::Reg(ro), CountedLoopLimit::Reg(ri))
                | (CountedLoopLimit::ArrLen { reg: ro, .. }, CountedLoopLimit::Reg(ri))
                    if ro == ri =>
                {
                    outer.inclusive || !inner_inc
                }
                (CountedLoopLimit::Const(co), CountedLoopLimit::Const(ci)) if ci >= 0 => {
                    i64::from(co) - i64::from(!outer.inclusive)
                        >= i64::from(ci) - i64::from(!inner_inc)
                }
                _ => false,
            };
            if outer_implies_inner {
                covered |= outer.guarded_arrays_mask;
            }
        }
        arr_scratch.loops[i].oob_check_mask &= !covered;
    }
}

/// Lowers an `i32` + non-escaping local dense-array looping function into raw
/// unboxed `i32`/`i8` Cranelift SSA with register-resident `(data, len, cap)`
/// buffers, dominating `I32Range` tracking, speculative counted-loop preheader
/// bounds/overflow guards, and clean deoptimization fallback on overflow or
/// out-of-bounds access.
#[allow(clippy::too_many_arguments)]
fn lower_i32_array_function(
    compiled: &CompiledModule,
    proto: &FunctionProto,
    plan: &I32ArrayPlan,
    helpers: &mut HelperTable,
    cl_module: &mut dyn ClModule,
    scratch: &mut CompilerScratch,
    ptr_ty: types::Type,
) -> Result<(), String> {
    let mut b = FunctionBuilder::new(&mut scratch.ctx.func, &mut scratch.fb_ctx);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;
    let arity = proto.arity as usize;

    let arr_scratch = &mut scratch.i32_array;
    analyze_i32_array_counted_loops(proto, plan, arr_scratch);

    let has_backedge = &mut scratch.i32_has_backedge;
    has_backedge.clear();
    has_backedge.resize(code_len, false);
    let mut entry_prefix_end = code_len;
    let mut any_backedge = false;
    for (pc, &instr) in proto.code.iter().enumerate() {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            entry_prefix_end = entry_prefix_end.min(t).min(pc);
            if t <= pc && arr_scratch.backedge_loop[pc] == u32::MAX {
                has_backedge[t] = true;
                any_backedge = true;
            }
        } else if matches!(instr, Instr::Return { .. }) {
            entry_prefix_end = entry_prefix_end.min(pc);
        }
    }

    let entry_consts = &mut scratch.i32_entry_consts;
    entry_consts.clear();
    if any_backedge || !arr_scratch.loops.is_empty() {
        entry_consts.resize(num_regs, EntryConst::None);
        for (pc, &instr) in proto.code.iter().enumerate() {
            match instr {
                Instr::LoadInt { dst, imm } if pc < entry_prefix_end => {
                    let slot = &mut entry_consts[dst as usize];
                    *slot = match *slot {
                        EntryConst::None => EntryConst::Const { load_pc: pc, imm },
                        EntryConst::Const { .. } | EntryConst::Invalid => EntryConst::Invalid,
                    };
                }
                Instr::LoadConst { dst, idx } if pc < entry_prefix_end => {
                    if let ConstValue::Int(imm) = compiled.constants[idx as usize] {
                        let slot = &mut entry_consts[dst as usize];
                        *slot = match *slot {
                            EntryConst::None => EntryConst::Const { load_pc: pc, imm },
                            EntryConst::Const { .. } | EntryConst::Invalid => EntryConst::Invalid,
                        };
                    } else {
                        entry_consts[dst as usize] = EntryConst::Invalid;
                    }
                }
                other => {
                    if let Some(dst) = i32_array_written_reg(other) {
                        entry_consts[dst as usize] = EntryConst::Invalid;
                    }
                }
            }
        }
    }

    let block_bounds = &mut scratch.i32_block_bounds;
    block_bounds.clear();
    block_bounds.resize(plan.target_count * num_regs, I32Range::TOP);
    let block_init = &mut scratch.i32_block_init;
    block_init.clear();
    block_init.resize(plan.target_count, false);
    block_init[0] = true;
    for pc in 1..code_len {
        let slot = plan.target_slot[pc];
        if has_backedge[pc] && slot != u32::MAX {
            let slot = slot as usize;
            let base = slot * num_regs;
            for (r, &ec) in entry_consts.iter().enumerate() {
                if let EntryConst::Const { load_pc, imm } = ec
                    && load_pc < pc
                {
                    block_bounds[base + r] = I32Range::constant(imm);
                }
            }
            block_init[slot] = true;
        }
    }
    let cur_bounds = &mut scratch.i32_cur_bounds;
    cur_bounds.clear();
    cur_bounds.resize(num_regs, I32Range::TOP);
    let taken_bounds = &mut scratch.i32_taken_bounds;
    taken_bounds.clear();
    taken_bounds.reserve(num_regs);

    let mut any_bulk_push = false;
    let mut bulk_push_count = 0usize;
    for lp in &arr_scratch.loops {
        if lp.bulk_push.is_some() {
            any_bulk_push = true;
            bulk_push_count += 1;
        }
    }
    let has_non_bulk_push = if plan.has_push {
        let total_pushes = proto
            .code
            .iter()
            .filter(|ins| matches!(ins, Instr::CallMethod { .. }))
            .count();
        total_pushes > bulk_push_count
    } else {
        false
    };

    let (grow_fn, fill_fn, free_fn, buf_slot) = if plan.has_push {
        let grow_ref = if has_non_bulk_push {
            let grow_id = helpers.get_or_declare(cl_module, Helper::LocalBufGrow)?;
            Some(cl_module.declare_func_in_func(grow_id, b.func))
        } else {
            None
        };
        let fill_ref = if any_bulk_push {
            let fill_id = helpers.get_or_declare(cl_module, Helper::LocalBufFill)?;
            Some(cl_module.declare_func_in_func(fill_id, b.func))
        } else {
            None
        };
        let free_id = helpers.get_or_declare(cl_module, Helper::LocalBufFree)?;
        let free_ref = cl_module.declare_func_in_func(free_id, b.func);
        let slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (2 * ptr_bytes * plan.num_arrays as i32) as u32,
            3,
        ));
        (grow_ref, fill_ref, Some(free_ref), Some(slot))
    } else {
        (None, None, None, None)
    };

    let entry_block = b.create_block();
    let pc_blocks = &mut scratch.pc_blocks;
    pc_blocks.clear();
    pc_blocks.resize(code_len, None);
    for (pc, &slot) in plan.target_slot.iter().enumerate() {
        if slot != u32::MAX && plan.state_init.get(slot as usize) {
            pc_blocks[pc] = if pc == 0 && !plan.pc0_targeted {
                Some(entry_block)
            } else {
                Some(b.create_block())
            };
        }
    }
    let ret_block = if plan.multi_return {
        let blk = b.create_block();
        b.append_block_param(blk, types::I32);
        Some(blk)
    } else {
        None
    };
    let deopt_block = b.create_block();
    b.set_cold_block(deopt_block);

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let zero_i32 = b.ins().iconst(types::I32, 0);
    let zero_i8 = b.ins().iconst(types::I8, 0);
    let one_i8 = b.ins().iconst(types::I8, 1);
    let zero_ptr = b.ins().iconst(ptr_ty, 0);
    let mut entry_params = [zero_i32; MAX_DIRECT_ARITY as usize];
    let params_slice = b.block_params(entry_block);
    entry_params[..params_slice.len()].copy_from_slice(params_slice);

    let i32_vars = &mut arr_scratch.i32_vars;
    let bool_vars = &mut arr_scratch.bool_vars;
    i32_vars.clear();
    bool_vars.clear();
    i32_vars.reserve(num_regs);
    bool_vars.reserve(num_regs);
    for r in 0..num_regs {
        let iv = if plan.reg_uses_i32.get(r) && (r >= arity || plan.reg_written.get(r)) {
            let var = b.declare_var(types::I32);
            let init = if r < arity {
                entry_params.get(r).copied().unwrap_or(zero_i32)
            } else {
                zero_i32
            };
            b.def_var(var, init);
            Some(var)
        } else {
            None
        };
        i32_vars.push(iv);

        let bv = if plan.reg_uses_bool.get(r) {
            let var = b.declare_var(types::I8);
            b.def_var(var, zero_i8);
            Some(var)
        } else {
            None
        };
        bool_vars.push(bv);
    }

    let mut arr_data = [Variable::from_u32(0); MAX_LOCAL_ARRAYS];
    let mut arr_len = [Variable::from_u32(0); MAX_LOCAL_ARRAYS];
    let mut arr_cap = [None; MAX_LOCAL_ARRAYS];
    for slot in 0..plan.num_arrays {
        let dv = b.declare_var(ptr_ty);
        let lv = b.declare_var(ptr_ty);
        b.def_var(dv, zero_ptr);
        b.def_var(lv, zero_ptr);
        arr_data[slot] = dv;
        arr_len[slot] = lv;
        if has_non_bulk_push {
            let cv = b.declare_var(ptr_ty);
            b.def_var(cv, zero_ptr);
            arr_cap[slot] = Some(cv);
        }
    }
    if let Some(bs) = buf_slot {
        for slot in 0..plan.num_arrays {
            let base = (slot as i32) * (2 * ptr_bytes);
            b.ins().stack_store(ptr_ty, zero_ptr, bs, base);
            b.ins().stack_store(ptr_ty, zero_ptr, bs, base + ptr_bytes);
        }
    }

    if plan.pc0_targeted {
        b.ins().jump(pc_blocks[0].unwrap(), &[]);
    }

    let emit_free_all = |b: &mut FunctionBuilder<'_>| {
        let (Some(free_ref), Some(bs)) = (free_fn, buf_slot) else {
            return;
        };
        for (slot, &elem_kind) in plan.elem_kinds[..plan.num_arrays].iter().enumerate() {
            let elem_size: i32 = match elem_kind {
                LocalElemKind::Bool => 1,
                LocalElemKind::I32 => 4,
                LocalElemKind::Unknown => continue,
            };
            let base = (slot as i32) * (2 * ptr_bytes);
            let cap = b.ins().stack_load(ptr_ty, ptr_ty, bs, base + ptr_bytes);
            let has_alloc = b.ins().icmp_imm_s(IntCC::NotEqual, cap, 0);
            let do_free = b.create_block();
            let next = b.create_block();
            b.ins().brif(has_alloc, do_free, &[], next, &[]);

            b.switch_to_block(do_free);
            let data = b.ins().stack_load(ptr_ty, ptr_ty, bs, base);
            let es_v = b.ins().iconst(types::I32, i64::from(elem_size));
            b.ins().call(free_ref, &[data, cap, es_v]);
            b.ins().jump(next, &[]);

            b.switch_to_block(next);
        }
    };

    let mut hoisted_arr_data: [Option<(Value, usize)>; MAX_LOCAL_ARRAYS] = [None; MAX_LOCAL_ARRAYS];

    let state = &mut arr_scratch.state;
    state.clear();
    state.resize(num_regs, I32ArrRegTy::Invalid);

    macro_rules! use_i32 {
        ($reg:expr) => {{
            let idx = $reg as usize;
            if let Some(var) = i32_vars[idx] {
                b.use_var(var)
            } else {
                entry_params[idx]
            }
        }};
    }

    for start_pc in 0..code_len {
        let slot_u32 = plan.target_slot[start_pc];
        if slot_u32 == u32::MAX {
            continue;
        }
        let slot = slot_u32 as usize;
        if !plan.state_init.get(slot) {
            continue;
        }
        if start_pc > 0 || plan.pc0_targeted {
            b.switch_to_block(pc_blocks[start_pc].unwrap());
        }
        let state_base = slot * num_regs;
        state.copy_from_slice(&plan.entry_states[state_base..state_base + num_regs]);
        let mut cur_feasible = if block_init[slot] {
            cur_bounds.copy_from_slice(&block_bounds[state_base..state_base + num_regs]);
            true
        } else {
            cur_bounds.fill(I32Range::TOP);
            false
        };

        let mut pc = start_pc;
        let hdr_loop = arr_scratch.header_loop[start_pc];
        if hdr_loop != u32::MAX {
            let lp = &mut arr_scratch.loops[hdr_loop as usize];
            if let CountedLoopLimit::ArrLen { reg, slot: arr_s } = lp.limit {
                let len = b.use_var(arr_len[arr_s as usize]);
                let len32 = if ptr_ty == types::I32 {
                    len
                } else {
                    b.ins().ireduce(types::I32, len)
                };
                b.def_var(i32_vars[reg as usize].unwrap(), len32);
                state[reg as usize] = I32ArrRegTy::I32;
                cur_bounds[reg as usize] = I32Range {
                    min: 0,
                    max: i32::MAX,
                };
            }

            let iv_val = use_i32!(lp.iv);
            let entry_cond = match lp.limit {
                CountedLoopLimit::Const(imm) => {
                    b.ins()
                        .icmp_imm_s(IntCC::SignedLessThan, iv_val, i64::from(imm))
                }
                CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. } => {
                    let lv = use_i32!(r);
                    let cc = if lp.inclusive {
                        IntCC::SignedLessThanOrEqual
                    } else {
                        IntCC::SignedLessThan
                    };
                    b.ins().icmp(cc, iv_val, lv)
                }
            };

            if cur_feasible {
                taken_bounds.clear();
                taken_bounds.extend_from_slice(cur_bounds);
                let exit_feasible = match (lp.limit, lp.inclusive) {
                    (CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. }, false) => {
                        refine_ge(taken_bounds, lp.iv, r)
                    }
                    (CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. }, true) => {
                        refine_gt(taken_bounds, lp.iv, r)
                    }
                    (CountedLoopLimit::Const(imm), false) => {
                        refine_ge_imm(taken_bounds, lp.iv, imm as i16)
                    }
                    (CountedLoopLimit::Const(_), true) => unreachable!(),
                };
                if exit_feasible {
                    merge_target_bounds(
                        lp.exit_pc,
                        taken_bounds,
                        &plan.target_slot,
                        block_bounds,
                        block_init,
                        num_regs,
                    );
                }

                let enter_feasible = match (lp.limit, lp.inclusive) {
                    (CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. }, false) => {
                        refine_lt(cur_bounds, lp.iv, r)
                    }
                    (CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. }, true) => {
                        refine_le(cur_bounds, lp.iv, r)
                    }
                    (CountedLoopLimit::Const(imm), false) => {
                        refine_lt_imm(cur_bounds, lp.iv, imm as i16)
                    }
                    (CountedLoopLimit::Const(_), true) => unreachable!(),
                };
                if !enter_feasible {
                    cur_feasible = false;
                    cur_bounds.fill(I32Range::TOP);
                }
            }

            let need_iv_nonneg = lp.guarded_arrays_mask != 0
                && (!cur_feasible || cur_bounds[lp.iv as usize].min < 0);
            let need_step_nonneg = match lp.step {
                CountedLoopStep::Const(_) => false,
                CountedLoopStep::Reg(sr) => !cur_feasible || cur_bounds[sr as usize].min < 0,
            };
            let oob_slots_mask = lp.oob_check_mask;
            let need_ovf_check = match lp.step {
                CountedLoopStep::Const(0) => false,
                CountedLoopStep::Const(1) if !lp.inclusive => false,
                _ => {
                    if cur_feasible {
                        let limit_max = match lp.limit {
                            CountedLoopLimit::Const(imm) => imm,
                            CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. } => {
                                cur_bounds[r as usize].max
                            }
                        };
                        let (step_min, step_max) = match lp.step {
                            CountedLoopStep::Const(c) => (c, c),
                            CountedLoopStep::Reg(sr) => {
                                (cur_bounds[sr as usize].min, cur_bounds[sr as usize].max)
                            }
                        };
                        let max_next =
                            i64::from(limit_max) - i64::from(!lp.inclusive) + i64::from(step_max);
                        !(step_min >= 0 && max_next <= i64::from(i32::MAX))
                    } else {
                        true
                    }
                }
            };
            let needs_guard =
                need_iv_nonneg || need_step_nonneg || oob_slots_mask != 0 || need_ovf_check;

            let exit_blk = pc_blocks[lp.exit_pc].unwrap();

            if let Some(bf) = lp.bulk_push {
                let fill_block = b.create_block();
                b.ins().brif(entry_cond, fill_block, &[], exit_blk, &[]);
                b.switch_to_block(fill_block);

                let CountedLoopStep::Const(step_c) = lp.step else {
                    unreachable!("bulk_push requires positive constant step");
                };
                let iv64 = b.ins().sextend(types::I64, iv_val);
                let limit64 = match lp.limit {
                    CountedLoopLimit::Const(imm) => b.ins().iconst(types::I64, i64::from(imm)),
                    CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. } => {
                        let lv = use_i32!(r);
                        b.ins().sextend(types::I64, lv)
                    }
                };
                let diff = b.ins().isub(limit64, iv64);
                let (trip, next_iv64) = if step_c == 1 {
                    let trip = if lp.inclusive {
                        b.ins().iadd_imm_s(diff, 1)
                    } else {
                        diff
                    };
                    let next_iv64 = if lp.inclusive {
                        b.ins().iadd_imm_s(limit64, 1)
                    } else {
                        limit64
                    };
                    (trip, next_iv64)
                } else {
                    let span = if lp.inclusive {
                        diff
                    } else {
                        b.ins().iadd_imm_s(diff, -1)
                    };
                    let q = b.ins().udiv_imm_s(span, i64::from(step_c));
                    let trip = b.ins().iadd_imm_s(q, 1);
                    let adv = b.ins().imul_imm_s(trip, i64::from(step_c));
                    let next_iv64 = b.ins().iadd(iv64, adv);
                    (trip, next_iv64)
                };

                if !(step_c == 1 && !lp.inclusive) {
                    let max_i32 = b.ins().iconst(types::I64, i64::from(i32::MAX));
                    let iv_ovf = b.ins().icmp(IntCC::SignedGreaterThan, next_iv64, max_i32);
                    let ok_blk = b.create_block();
                    b.ins().brif(iv_ovf, deopt_block, &[], ok_blk, &[]);
                    b.switch_to_block(ok_blk);
                }

                let next_iv32 = b.ins().ireduce(types::I32, next_iv64);
                let arr_s = bf.arr_slot as usize;
                let elem_kind = plan.elem_kinds[arr_s];
                let elem_size: i32 = match elem_kind {
                    LocalElemKind::Bool => 1,
                    LocalElemKind::I32 => 4,
                    LocalElemKind::Unknown => unreachable!("excluded by bulk_push analysis"),
                };
                let bs = buf_slot.unwrap();
                let slot_off = (arr_s as i32) * (2 * ptr_bytes);

                for (offset, &instr) in proto.code[lp.body_pc..lp.backedge_pc].iter().enumerate() {
                    let bpc = lp.body_pc + offset;
                    if bpc == bf.add_pc && bf.add_pc != bf.step_pc {
                        if let Some(tmp) = bf.step_tmp {
                            b.def_var(i32_vars[tmp as usize].unwrap(), next_iv32);
                            state[tmp as usize] = I32ArrRegTy::I32;
                            cur_bounds[tmp as usize] = I32Range::TOP;
                        }
                        continue;
                    }
                    if bpc == bf.step_pc {
                        b.def_var(i32_vars[lp.iv as usize].unwrap(), next_iv32);
                        state[lp.iv as usize] = I32ArrRegTy::I32;
                        cur_bounds[lp.iv as usize] = I32Range::TOP;
                        continue;
                    }
                    if bpc == bf.push_pc {
                        let val_u32 = match elem_kind {
                            LocalElemKind::Bool => {
                                let v = b.use_var(bool_vars[bf.val_reg as usize].unwrap());
                                b.ins().uextend(types::I32, v)
                            }
                            LocalElemKind::I32 => use_i32!(bf.val_reg),
                            LocalElemKind::Unknown => unreachable!(),
                        };
                        let old_len = b.use_var(arr_len[arr_s]);
                        let bs_addr = b.ins().stack_addr(ptr_ty, bs, slot_off);
                        let es_v = b.ins().iconst(types::I32, i64::from(elem_size));
                        let call = b
                            .ins()
                            .call(fill_fn.unwrap(), &[bs_addr, old_len, trip, val_u32, es_v]);
                        let ok = b.inst_results(call)[0];
                        let ok_bool = b.ins().icmp_imm_s(IntCC::NotEqual, ok, 0);
                        let reload_blk = b.create_block();
                        b.ins().brif(ok_bool, reload_blk, &[], deopt_block, &[]);

                        b.switch_to_block(reload_blk);
                        let new_data = b.ins().stack_load(ptr_ty, ptr_ty, bs, slot_off);
                        b.def_var(arr_data[arr_s], new_data);
                        if let Some(cv) = arr_cap[arr_s] {
                            let new_cap =
                                b.ins().stack_load(ptr_ty, ptr_ty, bs, slot_off + ptr_bytes);
                            b.def_var(cv, new_cap);
                        }
                        let trip_ptr = if ptr_ty == types::I64 {
                            trip
                        } else {
                            b.ins().ireduce(ptr_ty, trip)
                        };
                        let new_len = b.ins().iadd(old_len, trip_ptr);
                        b.def_var(arr_len[arr_s], new_len);
                        let new_len32 = if ptr_ty == types::I32 {
                            new_len
                        } else {
                            b.ins().ireduce(types::I32, new_len)
                        };
                        b.def_var(i32_vars[bf.dst_reg as usize].unwrap(), new_len32);
                        state[bf.dst_reg as usize] = I32ArrRegTy::I32;
                        cur_bounds[bf.dst_reg as usize] = I32Range {
                            min: 1,
                            max: i32::MAX,
                        };
                        continue;
                    }
                    match instr {
                        Instr::Nop => {}
                        Instr::LoadTrue { dst } => {
                            b.def_var(bool_vars[dst as usize].unwrap(), one_i8);
                            state[dst as usize] = I32ArrRegTy::Bool;
                            cur_bounds[dst as usize] = I32Range::TOP;
                        }
                        Instr::LoadFalse { dst } => {
                            b.def_var(bool_vars[dst as usize].unwrap(), zero_i8);
                            state[dst as usize] = I32ArrRegTy::Bool;
                            cur_bounds[dst as usize] = I32Range::TOP;
                        }
                        Instr::LoadInt { dst, imm } => {
                            let v = if imm == 0 {
                                zero_i32
                            } else {
                                b.ins().iconst(types::I32, i64::from(imm))
                            };
                            b.def_var(i32_vars[dst as usize].unwrap(), v);
                            state[dst as usize] = I32ArrRegTy::I32;
                            cur_bounds[dst as usize] = I32Range::constant(imm);
                        }
                        Instr::LoadConst { dst, idx } => match compiled.constants[idx as usize] {
                            ConstValue::Int(i) => {
                                let v = if i == 0 {
                                    zero_i32
                                } else {
                                    b.ins().iconst(types::I32, i64::from(i))
                                };
                                b.def_var(i32_vars[dst as usize].unwrap(), v);
                                state[dst as usize] = I32ArrRegTy::I32;
                                cur_bounds[dst as usize] = I32Range::constant(i);
                            }
                            ConstValue::Bool(val) => {
                                let v = if val { one_i8 } else { zero_i8 };
                                b.def_var(bool_vars[dst as usize].unwrap(), v);
                                state[dst as usize] = I32ArrRegTy::Bool;
                                cur_bounds[dst as usize] = I32Range::TOP;
                            }
                            _ => unreachable!("excluded by analyze_i32_array_body"),
                        },
                        Instr::ToNumeric { dst, src } => {
                            let v = use_i32!(src);
                            b.def_var(i32_vars[dst as usize].unwrap(), v);
                            state[dst as usize] = I32ArrRegTy::I32;
                            cur_bounds[dst as usize] = cur_bounds[src as usize];
                        }
                        Instr::Move { dst, src } => match state[src as usize] {
                            I32ArrRegTy::I32 => {
                                let v = use_i32!(src);
                                b.def_var(i32_vars[dst as usize].unwrap(), v);
                                state[dst as usize] = I32ArrRegTy::I32;
                                cur_bounds[dst as usize] = cur_bounds[src as usize];
                            }
                            I32ArrRegTy::Bool => {
                                let v = b.use_var(bool_vars[src as usize].unwrap());
                                b.def_var(bool_vars[dst as usize].unwrap(), v);
                                state[dst as usize] = I32ArrRegTy::Bool;
                                cur_bounds[dst as usize] = I32Range::TOP;
                            }
                            I32ArrRegTy::LocalArr(s) => {
                                state[dst as usize] = I32ArrRegTy::LocalArr(s);
                                cur_bounds[dst as usize] = I32Range::TOP;
                            }
                            I32ArrRegTy::Invalid => {
                                unreachable!("excluded by analyze_i32_array_body")
                            }
                        },
                        _ => unreachable!("excluded by bulk_push analysis"),
                    }
                }

                if cur_feasible {
                    let exit_feasible = match (lp.limit, lp.inclusive) {
                        (
                            CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. },
                            false,
                        ) => refine_ge(cur_bounds, lp.iv, r),
                        (
                            CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. },
                            true,
                        ) => refine_gt(cur_bounds, lp.iv, r),
                        (CountedLoopLimit::Const(imm), false) => {
                            refine_ge_imm(cur_bounds, lp.iv, imm as i16)
                        }
                        (CountedLoopLimit::Const(_), true) => unreachable!(),
                    };
                    if exit_feasible {
                        merge_target_bounds(
                            lp.exit_pc,
                            cur_bounds,
                            &plan.target_slot,
                            block_bounds,
                            block_init,
                            num_regs,
                        );
                    }
                }
                b.ins().jump(exit_blk, &[]);
                continue;
            }

            let body_block = b.create_block();
            lp.body_block = Some(body_block);

            if !needs_guard {
                for (arr_s, hoisted) in hoisted_arr_data[..plan.num_arrays].iter_mut().enumerate() {
                    if (lp.accessed_slots_mask & (1u8 << arr_s)) != 0
                        && (lp.pushed_slots_mask & (1u8 << arr_s)) == 0
                        && hoisted.is_none_or(|(_, end_pc)| start_pc > end_pc)
                    {
                        *hoisted = Some((b.use_var(arr_data[arr_s]), lp.backedge_pc));
                    }
                }
                b.ins().brif(entry_cond, body_block, &[], exit_blk, &[]);
            } else {
                let guard_block = b.create_block();
                b.ins().brif(entry_cond, guard_block, &[], exit_blk, &[]);
                b.switch_to_block(guard_block);
                for (arr_s, hoisted) in hoisted_arr_data[..plan.num_arrays].iter_mut().enumerate() {
                    if (lp.accessed_slots_mask & (1u8 << arr_s)) != 0
                        && (lp.pushed_slots_mask & (1u8 << arr_s)) == 0
                        && hoisted.is_none_or(|(_, end_pc)| start_pc > end_pc)
                    {
                        *hoisted = Some((b.use_var(arr_data[arr_s]), lp.backedge_pc));
                    }
                }

                let mut bad: Option<Value> = None;
                let mut add_bad = |b: &mut FunctionBuilder<'_>, flag: Value| {
                    bad = Some(match bad {
                        None => flag,
                        Some(prev) => b.ins().bor(prev, flag),
                    });
                };

                if need_iv_nonneg {
                    let iv_v = use_i32!(lp.iv);
                    let f = b.ins().icmp_imm_s(IntCC::SignedLessThan, iv_v, 0);
                    add_bad(&mut b, f);
                }
                if need_step_nonneg {
                    let CountedLoopStep::Reg(sr) = lp.step else {
                        unreachable!();
                    };
                    let sv = use_i32!(sr);
                    let f = b.ins().icmp_imm_s(IntCC::SignedLessThan, sv, 0);
                    add_bad(&mut b, f);
                }
                if oob_slots_mask != 0 {
                    let limit_ptr = match lp.limit {
                        CountedLoopLimit::Const(imm) => b.ins().iconst(ptr_ty, i64::from(imm)),
                        CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. } => {
                            let lv = use_i32!(r);
                            if ptr_ty == types::I32 {
                                lv
                            } else {
                                b.ins().sextend(ptr_ty, lv)
                            }
                        }
                    };
                    let cc = if lp.inclusive {
                        IntCC::UnsignedGreaterThanOrEqual
                    } else {
                        IntCC::UnsignedGreaterThan
                    };
                    for (arr_s, &len_var) in arr_len[..plan.num_arrays].iter().enumerate() {
                        if (oob_slots_mask & (1u8 << arr_s)) != 0 {
                            let len = b.use_var(len_var);
                            let f = b.ins().icmp(cc, limit_ptr, len);
                            add_bad(&mut b, f);
                        }
                    }
                }
                if need_ovf_check {
                    let step_v = match lp.step {
                        CountedLoopStep::Const(c) => b.ins().iconst(types::I32, i64::from(c)),
                        CountedLoopStep::Reg(sr) => use_i32!(sr),
                    };
                    let max_iv = match lp.limit {
                        CountedLoopLimit::Const(imm) => b
                            .ins()
                            .iconst(types::I32, i64::from(imm) - i64::from(!lp.inclusive)),
                        CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. } => {
                            let lv = use_i32!(r);
                            if lp.inclusive {
                                lv
                            } else {
                                b.ins().iadd_imm_s(lv, -1)
                            }
                        }
                    };
                    let (_, ovf) = b.ins().sadd_overflow(max_iv, step_v);
                    add_bad(&mut b, ovf);
                }
                b.ins()
                    .brif(bad.unwrap(), deopt_block, &[], body_block, &[]);
            }

            b.switch_to_block(body_block);
            let pre_iv_bounds = if cur_feasible {
                cur_bounds[lp.iv as usize]
            } else {
                I32Range::TOP
            };
            let pre_limit_max = match lp.limit {
                CountedLoopLimit::Const(imm) => imm,
                CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. } => {
                    if cur_feasible {
                        cur_bounds[r as usize].max
                    } else {
                        i32::MAX
                    }
                }
            };
            for (r, bound) in cur_bounds.iter_mut().enumerate() {
                if lp.written_regs.get(r) {
                    *bound = I32Range::TOP;
                    if let Some(EntryConst::Const { load_pc, imm }) = entry_consts.get(r).copied()
                        && load_pc < lp.body_pc
                    {
                        *bound = I32Range::constant(imm);
                    }
                } else if !cur_feasible {
                    *bound = I32Range::TOP;
                }
            }
            if let CountedLoopLimit::ArrLen { reg, .. } = lp.limit {
                cur_bounds[reg as usize] = I32Range {
                    min: 0,
                    max: i32::MAX,
                };
            }
            if let CountedLoopStep::Reg(sr) = lp.step {
                let mut sb = cur_bounds[sr as usize];
                sb.min = sb.min.max(0);
                if sb.min <= sb.max {
                    cur_bounds[sr as usize] = sb;
                }
            }
            if let CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. } = lp.limit {
                let mut lb = cur_bounds[r as usize];
                if lp.guarded_arrays_mask != 0 {
                    lb.min = lb.min.max(i32::from(!lp.inclusive));
                    if lp.inclusive {
                        lb.max = lb.max.min(i32::MAX - 1);
                    }
                }
                if let CountedLoopStep::Const(c) = lp.step
                    && c > 0
                {
                    let cap = if lp.inclusive {
                        i32::MAX - c
                    } else {
                        i32::MAX - (c - 1)
                    };
                    lb.max = lb.max.min(cap);
                }
                if lb.min <= lb.max {
                    cur_bounds[r as usize] = lb;
                }
            }

            let mut iv_min = pre_iv_bounds.min;
            if lp.guarded_arrays_mask != 0 {
                iv_min = iv_min.max(0);
            }
            let mut iv_max = if lp.inclusive {
                pre_limit_max
            } else if pre_limit_max > i32::MIN {
                pre_limit_max - 1
            } else {
                i32::MIN
            };
            if let CountedLoopStep::Const(c) = lp.step
                && c > 0
            {
                iv_max = iv_max.min(i32::MAX - c);
            }
            if lp.guarded_arrays_mask != 0 {
                iv_max = iv_max.min(i32::MAX - 1);
            }
            if iv_min <= iv_max {
                cur_bounds[lp.iv as usize] = I32Range {
                    min: iv_min,
                    max: iv_max,
                };
            }
            cur_feasible = true;
            pc = lp.body_pc;
        }

        macro_rules! finish_checked_i32 {
            ($dst:expr, $val:expr, $ovf:expr, $range:expr) => {{
                b.def_var(i32_vars[$dst as usize].unwrap(), $val);
                state[$dst as usize] = I32ArrRegTy::I32;
                cur_bounds[$dst as usize] = $range;
                let next_pc = pc + 1;
                if next_pc < code_len && plan.target_slot[next_pc] != u32::MAX {
                    if cur_feasible {
                        merge_target_bounds(
                            next_pc,
                            cur_bounds,
                            &plan.target_slot,
                            block_bounds,
                            block_init,
                            num_regs,
                        );
                    }
                    b.ins()
                        .brif($ovf, deopt_block, &[], pc_blocks[next_pc].unwrap(), &[]);
                    break;
                }
                let ok = b.create_block();
                b.ins().brif($ovf, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
            }};
        }

        loop {
            if pc > start_pc && plan.target_slot[pc] != u32::MAX {
                if cur_feasible {
                    merge_target_bounds(
                        pc,
                        cur_bounds,
                        &plan.target_slot,
                        block_bounds,
                        block_init,
                        num_regs,
                    );
                }
                b.ins().jump(pc_blocks[pc].unwrap(), &[]);
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { dst, imm } => {
                    let v = if imm == 0 {
                        zero_i32
                    } else {
                        b.ins().iconst(types::I32, i64::from(imm))
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::constant(imm);
                }
                Instr::LoadConst { dst, idx } => match compiled.constants[idx as usize] {
                    ConstValue::Int(i) => {
                        let v = if i == 0 {
                            zero_i32
                        } else {
                            b.ins().iconst(types::I32, i64::from(i))
                        };
                        b.def_var(i32_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = I32ArrRegTy::I32;
                        cur_bounds[dst as usize] = I32Range::constant(i);
                    }
                    ConstValue::Bool(val) => {
                        let v = if val { one_i8 } else { zero_i8 };
                        b.def_var(bool_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = I32ArrRegTy::Bool;
                        cur_bounds[dst as usize] = I32Range::TOP;
                    }
                    _ => unreachable!("excluded by analyze_i32_array_body"),
                },
                Instr::LoadTrue { dst } => {
                    b.def_var(bool_vars[dst as usize].unwrap(), one_i8);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::LoadFalse { dst } => {
                    b.def_var(bool_vars[dst as usize].unwrap(), zero_i8);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::NewArray { dst, count: 0, .. } => {
                    let mut arr_s = 0u8;
                    for &prev in &proto.code[..pc] {
                        if matches!(prev, Instr::NewArray { .. }) {
                            arr_s += 1;
                        }
                    }
                    state[dst as usize] = I32ArrRegTy::LocalArr(arr_s);
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::ToNumeric { dst, src } => {
                    let v = use_i32!(src);
                    b.def_var(i32_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = cur_bounds[src as usize];
                }
                Instr::Move { dst, src } => match state[src as usize] {
                    I32ArrRegTy::I32 => {
                        let v = use_i32!(src);
                        b.def_var(i32_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = I32ArrRegTy::I32;
                        cur_bounds[dst as usize] = cur_bounds[src as usize];
                    }
                    I32ArrRegTy::Bool => {
                        let v = b.use_var(bool_vars[src as usize].unwrap());
                        b.def_var(bool_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = I32ArrRegTy::Bool;
                        cur_bounds[dst as usize] = I32Range::TOP;
                    }
                    I32ArrRegTy::LocalArr(arr_s) => {
                        state[dst as usize] = I32ArrRegTy::LocalArr(arr_s);
                        cur_bounds[dst as usize] = I32Range::TOP;
                    }
                    I32ArrRegTy::Invalid => unreachable!("excluded by analyze_i32_array_body"),
                },
                Instr::Add { dst, lhs, rhs } => {
                    let a_range = cur_bounds[lhs as usize];
                    let b_range = cur_bounds[rhs as usize];
                    let lo = i64::from(a_range.min) + i64::from(b_range.min);
                    let hi = i64::from(a_range.max) + i64::from(b_range.max);
                    let exact = i32_in_range(lo, hi);
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    if exact.is_some() || arr_scratch.unchecked_step[pc] {
                        let sum = b.ins().iadd(a, c);
                        b.def_var(i32_vars[dst as usize].unwrap(), sum);
                        state[dst as usize] = I32ArrRegTy::I32;
                        cur_bounds[dst as usize] =
                            exact.unwrap_or_else(|| i32_clamped_range(lo, hi));
                    } else {
                        let (sum, ovf) = b.ins().sadd_overflow(a, c);
                        finish_checked_i32!(dst, sum, ovf, i32_clamped_range(lo, hi));
                    }
                }
                Instr::AddIntImm { dst, lhs, imm } => {
                    let a_range = cur_bounds[lhs as usize];
                    let lo = i64::from(a_range.min) + i64::from(imm);
                    let hi = i64::from(a_range.max) + i64::from(imm);
                    let exact = i32_in_range(lo, hi);
                    let a = use_i32!(lhs);
                    if exact.is_some() || arr_scratch.unchecked_step[pc] {
                        let sum = b.ins().iadd_imm_s(a, i64::from(imm));
                        b.def_var(i32_vars[dst as usize].unwrap(), sum);
                        state[dst as usize] = I32ArrRegTy::I32;
                        cur_bounds[dst as usize] =
                            exact.unwrap_or_else(|| i32_clamped_range(lo, hi));
                    } else {
                        let c = b.ins().iconst(types::I32, i64::from(imm));
                        let (sum, ovf) = b.ins().sadd_overflow(a, c);
                        finish_checked_i32!(dst, sum, ovf, i32_clamped_range(lo, hi));
                    }
                }
                Instr::Sub { dst, lhs, rhs } => {
                    let a_range = cur_bounds[lhs as usize];
                    let b_range = cur_bounds[rhs as usize];
                    let lo = i64::from(a_range.min) - i64::from(b_range.max);
                    let hi = i64::from(a_range.max) - i64::from(b_range.min);
                    let exact = i32_in_range(lo, hi);
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    if let Some(r) = exact {
                        let diff = b.ins().isub(a, c);
                        b.def_var(i32_vars[dst as usize].unwrap(), diff);
                        state[dst as usize] = I32ArrRegTy::I32;
                        cur_bounds[dst as usize] = r;
                    } else {
                        let (diff, ovf) = b.ins().ssub_overflow(a, c);
                        finish_checked_i32!(dst, diff, ovf, i32_clamped_range(lo, hi));
                    }
                }
                Instr::SubIntImm { dst, lhs, imm } => {
                    let a_range = cur_bounds[lhs as usize];
                    let lo = i64::from(a_range.min) - i64::from(imm);
                    let hi = i64::from(a_range.max) - i64::from(imm);
                    let exact = i32_in_range(lo, hi);
                    let a = use_i32!(lhs);
                    if let Some(r) = exact {
                        let diff = b.ins().iadd_imm_s(a, -i64::from(imm));
                        b.def_var(i32_vars[dst as usize].unwrap(), diff);
                        state[dst as usize] = I32ArrRegTy::I32;
                        cur_bounds[dst as usize] = r;
                    } else {
                        let c = b.ins().iconst(types::I32, i64::from(imm));
                        let (diff, ovf) = b.ins().ssub_overflow(a, c);
                        finish_checked_i32!(dst, diff, ovf, i32_clamped_range(lo, hi));
                    }
                }
                Instr::Mul { dst, lhs, rhs } => {
                    let a_range = cur_bounds[lhs as usize];
                    let b_range = cur_bounds[rhs as usize];
                    let p1 = i64::from(a_range.min) * i64::from(b_range.min);
                    let p2 = i64::from(a_range.min) * i64::from(b_range.max);
                    let p3 = i64::from(a_range.max) * i64::from(b_range.min);
                    let p4 = i64::from(a_range.max) * i64::from(b_range.max);
                    let p_min = p1.min(p2).min(p3).min(p4);
                    let p_max = p1.max(p2).max(p3).max(p4);
                    let exact_no_ovf = i32_in_range(p_min, p_max);
                    let a_zero = a_range.min <= 0 && a_range.max >= 0;
                    let a_neg = a_range.min < 0;
                    let b_zero = b_range.min <= 0 && b_range.max >= 0;
                    let b_neg = b_range.min < 0;
                    let can_be_neg_zero = (a_zero && b_neg) || (b_zero && a_neg);
                    let exact = if !can_be_neg_zero { exact_no_ovf } else { None };
                    if let Some(r) = exact {
                        let prod = if let Some(imm) = b_range.as_const() {
                            let a = use_i32!(lhs);
                            b.ins().imul_imm_s(a, i64::from(imm))
                        } else if let Some(imm) = a_range.as_const() {
                            let c = use_i32!(rhs);
                            b.ins().imul_imm_s(c, i64::from(imm))
                        } else {
                            let a = use_i32!(lhs);
                            let c = use_i32!(rhs);
                            b.ins().imul(a, c)
                        };
                        b.def_var(i32_vars[dst as usize].unwrap(), prod);
                        state[dst as usize] = I32ArrRegTy::I32;
                        cur_bounds[dst as usize] = r;
                    } else {
                        let a = use_i32!(lhs);
                        let c = use_i32!(rhs);
                        let (prod, mut ovf) = b.ins().smul_overflow(a, c);
                        if can_be_neg_zero {
                            let is_zero = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                            let neg_bits = b.ins().bor(a, c);
                            let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, neg_bits, 0);
                            let neg_zero = b.ins().band(is_zero, any_neg);
                            ovf = b.ins().bor(ovf, neg_zero);
                        }
                        finish_checked_i32!(dst, prod, ovf, i32_clamped_range(p_min, p_max));
                    }
                }
                Instr::Rem { dst, lhs, rhs } => {
                    let a_range = cur_bounds[lhs as usize];
                    let b_range = cur_bounds[rhs as usize];
                    let can_div_zero = b_range.min <= 0 && b_range.max >= 0;
                    let can_min_neg1 =
                        a_range.min == i32::MIN && b_range.min <= -1 && b_range.max >= -1;
                    let can_neg_zero = a_range.min < 0;
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    if can_div_zero || can_min_neg1 {
                        let unsafe_div = match (can_div_zero, can_min_neg1) {
                            (true, true) => {
                                let is_zero = b.ins().icmp_imm_s(IntCC::Equal, c, 0);
                                let is_min =
                                    b.ins().icmp_imm_s(IntCC::Equal, a, i64::from(i32::MIN));
                                let is_neg1 = b.ins().icmp_imm_s(IntCC::Equal, c, -1);
                                let min_neg1 = b.ins().band(is_min, is_neg1);
                                b.ins().bor(is_zero, min_neg1)
                            }
                            (true, false) => b.ins().icmp_imm_s(IntCC::Equal, c, 0),
                            (false, true) => {
                                let is_min =
                                    b.ins().icmp_imm_s(IntCC::Equal, a, i64::from(i32::MIN));
                                let is_neg1 = b.ins().icmp_imm_s(IntCC::Equal, c, -1);
                                b.ins().band(is_min, is_neg1)
                            }
                            (false, false) => unreachable!(),
                        };
                        let div_blk = b.create_block();
                        b.ins().brif(unsafe_div, deopt_block, &[], div_blk, &[]);
                        b.switch_to_block(div_blk);
                    }
                    let rem = b.ins().srem(a, c);
                    if can_neg_zero {
                        let rem_zero = b.ins().icmp_imm_s(IntCC::Equal, rem, 0);
                        let a_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, a, 0);
                        let neg_zero = b.ins().band(rem_zero, a_neg);
                        let ok = b.create_block();
                        b.ins().brif(neg_zero, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                    }
                    b.def_var(i32_vars[dst as usize].unwrap(), rem);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = if a_range.min >= 0 {
                        I32Range {
                            min: 0,
                            max: i32::MAX,
                        }
                    } else {
                        I32Range::TOP
                    };
                }
                Instr::BitAnd { dst, lhs, rhs } => {
                    let a_range = cur_bounds[lhs as usize];
                    let b_range = cur_bounds[rhs as usize];
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    let r = b.ins().band(a, c);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = if let Some(mask) = b_range.as_const()
                        && mask >= 0
                    {
                        I32Range { min: 0, max: mask }
                    } else if let Some(mask) = a_range.as_const()
                        && mask >= 0
                    {
                        I32Range { min: 0, max: mask }
                    } else {
                        I32Range::TOP
                    };
                }
                Instr::BitOr { dst, lhs, rhs } => {
                    if cur_bounds[rhs as usize].as_const() == Some(0) {
                        let a = use_i32!(lhs);
                        b.def_var(i32_vars[dst as usize].unwrap(), a);
                        cur_bounds[dst as usize] = cur_bounds[lhs as usize];
                    } else if cur_bounds[lhs as usize].as_const() == Some(0) {
                        let c = use_i32!(rhs);
                        b.def_var(i32_vars[dst as usize].unwrap(), c);
                        cur_bounds[dst as usize] = cur_bounds[rhs as usize];
                    } else {
                        let a = use_i32!(lhs);
                        let c = use_i32!(rhs);
                        let r = b.ins().bor(a, c);
                        b.def_var(i32_vars[dst as usize].unwrap(), r);
                        cur_bounds[dst as usize] = I32Range::TOP;
                    }
                    state[dst as usize] = I32ArrRegTy::I32;
                }
                Instr::BitXor { dst, lhs, rhs } => {
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    let r = b.ins().bxor(a, c);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Shl { dst, lhs, rhs } => {
                    let a = use_i32!(lhs);
                    let r = if let Some(shift) = cur_bounds[rhs as usize].as_const() {
                        b.ins().ishl_imm_s(a, i64::from(shift & 0x1f))
                    } else {
                        let c = use_i32!(rhs);
                        let amt = b.ins().band_imm_s(c, 0x1f);
                        b.ins().ishl(a, amt)
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Shr { dst, lhs, rhs } => {
                    let a = use_i32!(lhs);
                    let r = if let Some(shift) = cur_bounds[rhs as usize].as_const() {
                        b.ins().sshr_imm_s(a, i64::from(shift & 0x1f))
                    } else {
                        let c = use_i32!(rhs);
                        let amt = b.ins().band_imm_s(c, 0x1f);
                        b.ins().sshr(a, amt)
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::BitNot { dst, src } => {
                    let a = use_i32!(src);
                    let r = b.ins().bnot(a);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Inc { reg } => {
                    let a_range = cur_bounds[reg as usize];
                    let lo = i64::from(a_range.min) + 1;
                    let hi = i64::from(a_range.max) + 1;
                    let exact = i32_in_range(lo, hi);
                    let a = use_i32!(reg);
                    if exact.is_some() || arr_scratch.unchecked_step[pc] {
                        let sum = b.ins().iadd_imm_s(a, 1);
                        b.def_var(i32_vars[reg as usize].unwrap(), sum);
                        state[reg as usize] = I32ArrRegTy::I32;
                        cur_bounds[reg as usize] =
                            exact.unwrap_or_else(|| i32_clamped_range(lo, hi));
                    } else {
                        let one = b.ins().iconst(types::I32, 1);
                        let (sum, ovf) = b.ins().sadd_overflow(a, one);
                        finish_checked_i32!(reg, sum, ovf, i32_clamped_range(lo, hi));
                    }
                }
                Instr::Dec { reg } => {
                    let a_range = cur_bounds[reg as usize];
                    let lo = i64::from(a_range.min) - 1;
                    let hi = i64::from(a_range.max) - 1;
                    let exact = i32_in_range(lo, hi);
                    let a = use_i32!(reg);
                    if let Some(r) = exact {
                        let diff = b.ins().iadd_imm_s(a, -1);
                        b.def_var(i32_vars[reg as usize].unwrap(), diff);
                        state[reg as usize] = I32ArrRegTy::I32;
                        cur_bounds[reg as usize] = r;
                    } else {
                        let one = b.ins().iconst(types::I32, 1);
                        let (diff, ovf) = b.ins().ssub_overflow(a, one);
                        finish_checked_i32!(reg, diff, ovf, i32_clamped_range(lo, hi));
                    }
                }
                Instr::Neg { dst, src } => {
                    let a_range = cur_bounds[src as usize];
                    let exact = if a_range.min > i32::MIN && (a_range.min > 0 || a_range.max < 0) {
                        Some(I32Range {
                            min: -a_range.max,
                            max: -a_range.min,
                        })
                    } else {
                        None
                    };
                    let a = use_i32!(src);
                    let neg = if exact.is_some() {
                        b.ins().ineg(a)
                    } else {
                        let is_zero = b.ins().icmp_imm_s(IntCC::Equal, a, 0);
                        let is_min = b.ins().icmp_imm_s(IntCC::Equal, a, i64::from(i32::MIN));
                        let bad = b.ins().bor(is_zero, is_min);
                        let ok = b.create_block();
                        b.ins().brif(bad, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        b.ins().ineg(a)
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), neg);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
                }
                Instr::Not { dst, src } => {
                    let r = match state[src as usize] {
                        I32ArrRegTy::Bool => {
                            let v = b.use_var(bool_vars[src as usize].unwrap());
                            b.ins().icmp_imm_s(IntCC::Equal, v, 0)
                        }
                        I32ArrRegTy::I32 => {
                            let v = use_i32!(src);
                            b.ins().icmp_imm_s(IntCC::Equal, v, 0)
                        }
                        _ => unreachable!("excluded by analyze_i32_array_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Lt { dst, lhs, rhs } => {
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    let r = b.ins().icmp(IntCC::SignedLessThan, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Le { dst, lhs, rhs } => {
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    let r = b.ins().icmp(IntCC::SignedLessThanOrEqual, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Gt { dst, lhs, rhs } => {
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    let r = b.ins().icmp(IntCC::SignedGreaterThan, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Ge { dst, lhs, rhs } => {
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    let r = b.ins().icmp(IntCC::SignedGreaterThanOrEqual, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::StrictEq { dst, lhs, rhs } => {
                    let r = match (state[lhs as usize], state[rhs as usize]) {
                        (I32ArrRegTy::I32, I32ArrRegTy::I32) => {
                            let a = use_i32!(lhs);
                            let c = use_i32!(rhs);
                            b.ins().icmp(IntCC::Equal, a, c)
                        }
                        (I32ArrRegTy::Bool, I32ArrRegTy::Bool) => {
                            let a = b.use_var(bool_vars[lhs as usize].unwrap());
                            let c = b.use_var(bool_vars[rhs as usize].unwrap());
                            b.ins().icmp(IntCC::Equal, a, c)
                        }
                        _ => unreachable!("excluded by analyze_i32_array_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::StrictNe { dst, lhs, rhs } => {
                    let r = match (state[lhs as usize], state[rhs as usize]) {
                        (I32ArrRegTy::I32, I32ArrRegTy::I32) => {
                            let a = use_i32!(lhs);
                            let c = use_i32!(rhs);
                            b.ins().icmp(IntCC::NotEqual, a, c)
                        }
                        (I32ArrRegTy::Bool, I32ArrRegTy::Bool) => {
                            let a = b.use_var(bool_vars[lhs as usize].unwrap());
                            let c = b.use_var(bool_vars[rhs as usize].unwrap());
                            b.ins().icmp(IntCC::NotEqual, a, c)
                        }
                        _ => unreachable!("excluded by analyze_i32_array_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::GetProp { dst, obj, .. } => {
                    let I32ArrRegTy::LocalArr(arr_s) = state[obj as usize] else {
                        unreachable!("excluded by analyze_i32_array_body");
                    };
                    let len = b.use_var(arr_len[arr_s as usize]);
                    let len32 = if ptr_ty == types::I32 {
                        len
                    } else {
                        b.ins().ireduce(types::I32, len)
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), len32);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range {
                        min: 0,
                        max: i32::MAX,
                    };
                }
                Instr::CallMethod {
                    dst,
                    obj,
                    args_start,
                    argc: 1,
                    ..
                } => {
                    let I32ArrRegTy::LocalArr(arr_s) = state[obj as usize] else {
                        unreachable!("excluded by analyze_i32_array_body");
                    };
                    let arr_s = arr_s as usize;
                    let elem_kind = plan.elem_kinds[arr_s];
                    let elem_size: i32 = match elem_kind {
                        LocalElemKind::Bool => 1,
                        LocalElemKind::I32 => 4,
                        LocalElemKind::Unknown => {
                            unreachable!("excluded by analyze_i32_array_body")
                        }
                    };
                    let val = match elem_kind {
                        LocalElemKind::Bool => b.use_var(bool_vars[args_start as usize].unwrap()),
                        LocalElemKind::I32 => use_i32!(args_start),
                        LocalElemKind::Unknown => {
                            unreachable!("excluded by analyze_i32_array_body")
                        }
                    };

                    let len = b.use_var(arr_len[arr_s]);
                    let cap_var = arr_cap[arr_s].unwrap();
                    let cap = b.use_var(cap_var);
                    let need_grow = b.ins().icmp(IntCC::Equal, len, cap);
                    let grow_blk = b.create_block();
                    b.set_cold_block(grow_blk);
                    let store_blk = b.create_block();
                    b.ins().brif(need_grow, grow_blk, &[], store_blk, &[]);

                    b.switch_to_block(grow_blk);
                    let bs = buf_slot.unwrap();
                    let slot_off = (arr_s as i32) * (2 * ptr_bytes);
                    let bs_addr = b.ins().stack_addr(ptr_ty, bs, slot_off);
                    let es_v = b.ins().iconst(types::I32, i64::from(elem_size));
                    let call = b.ins().call(grow_fn.unwrap(), &[bs_addr, es_v]);
                    let ok = b.inst_results(call)[0];
                    let ok_bool = b.ins().icmp_imm_s(IntCC::NotEqual, ok, 0);
                    let reload_blk = b.create_block();
                    b.ins().brif(ok_bool, reload_blk, &[], deopt_block, &[]);

                    b.switch_to_block(reload_blk);
                    let new_data = b.ins().stack_load(ptr_ty, ptr_ty, bs, slot_off);
                    let new_cap = b.ins().stack_load(ptr_ty, ptr_ty, bs, slot_off + ptr_bytes);
                    b.def_var(arr_data[arr_s], new_data);
                    b.def_var(cap_var, new_cap);
                    b.ins().jump(store_blk, &[]);

                    b.switch_to_block(store_blk);
                    let data = b.use_var(arr_data[arr_s]);
                    let addr = if elem_size == 1 {
                        b.ins().iadd(data, len)
                    } else {
                        let off = b.ins().ishl_imm_s(len, 2);
                        b.ins().iadd(data, off)
                    };
                    b.ins().store(MachMemFlags::trusted(), val, addr, 0);
                    let new_len = b.ins().iadd_imm_s(len, 1);
                    b.def_var(arr_len[arr_s], new_len);
                    let len32 = if ptr_ty == types::I32 {
                        new_len
                    } else {
                        b.ins().ireduce(types::I32, new_len)
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), len32);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range {
                        min: 1,
                        max: i32::MAX,
                    };
                }
                Instr::GetElem { dst, obj, key } => {
                    let I32ArrRegTy::LocalArr(arr_s) = state[obj as usize] else {
                        unreachable!("excluded by analyze_i32_array_body");
                    };
                    let arr_s = arr_s as usize;
                    let idx32 = use_i32!(key);
                    let idx = if arr_scratch.unchecked_elem[pc] {
                        if ptr_ty == types::I32 {
                            idx32
                        } else {
                            b.ins().uextend(ptr_ty, idx32)
                        }
                    } else {
                        let idx = if ptr_ty == types::I32 {
                            idx32
                        } else if cur_bounds[key as usize].min >= 0 {
                            b.ins().uextend(ptr_ty, idx32)
                        } else {
                            b.ins().sextend(ptr_ty, idx32)
                        };
                        let len = b.use_var(arr_len[arr_s]);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx, len);
                        let ok_blk = b.create_block();
                        b.ins().brif(in_bounds, ok_blk, &[], deopt_block, &[]);
                        b.switch_to_block(ok_blk);
                        let mut kb = cur_bounds[key as usize];
                        kb.min = kb.min.max(0);
                        kb.max = kb.max.min(i32::MAX - 1);
                        if kb.min <= kb.max {
                            cur_bounds[key as usize] = kb;
                        }
                        idx
                    };
                    let data = match hoisted_arr_data[arr_s] {
                        Some((dv, end_pc)) if pc <= end_pc => dv,
                        _ => b.use_var(arr_data[arr_s]),
                    };
                    match plan.elem_kinds[arr_s] {
                        LocalElemKind::Bool => {
                            let addr = b.ins().iadd(data, idx);
                            let v = b.ins().load(types::I8, MachMemFlags::trusted(), addr, 0);
                            b.def_var(bool_vars[dst as usize].unwrap(), v);
                            state[dst as usize] = I32ArrRegTy::Bool;
                        }
                        LocalElemKind::I32 => {
                            let off = b.ins().ishl_imm_s(idx, 2);
                            let addr = b.ins().iadd(data, off);
                            let v = b.ins().load(types::I32, MachMemFlags::trusted(), addr, 0);
                            b.def_var(i32_vars[dst as usize].unwrap(), v);
                            state[dst as usize] = I32ArrRegTy::I32;
                        }
                        LocalElemKind::Unknown => {
                            unreachable!("excluded by analyze_i32_array_body")
                        }
                    }
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::SetElem { obj, key, val } => {
                    let I32ArrRegTy::LocalArr(arr_s) = state[obj as usize] else {
                        unreachable!("excluded by analyze_i32_array_body");
                    };
                    let arr_s = arr_s as usize;
                    let idx32 = use_i32!(key);
                    let idx = if arr_scratch.unchecked_elem[pc] {
                        if ptr_ty == types::I32 {
                            idx32
                        } else {
                            b.ins().uextend(ptr_ty, idx32)
                        }
                    } else {
                        let idx = if ptr_ty == types::I32 {
                            idx32
                        } else if cur_bounds[key as usize].min >= 0 {
                            b.ins().uextend(ptr_ty, idx32)
                        } else {
                            b.ins().sextend(ptr_ty, idx32)
                        };
                        let len = b.use_var(arr_len[arr_s]);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx, len);
                        let ok_blk = b.create_block();
                        b.ins().brif(in_bounds, ok_blk, &[], deopt_block, &[]);
                        b.switch_to_block(ok_blk);
                        let mut kb = cur_bounds[key as usize];
                        kb.min = kb.min.max(0);
                        kb.max = kb.max.min(i32::MAX - 1);
                        if kb.min <= kb.max {
                            cur_bounds[key as usize] = kb;
                        }
                        idx
                    };
                    let data = match hoisted_arr_data[arr_s] {
                        Some((dv, end_pc)) if pc <= end_pc => dv,
                        _ => b.use_var(arr_data[arr_s]),
                    };
                    match plan.elem_kinds[arr_s] {
                        LocalElemKind::Bool => {
                            let v = b.use_var(bool_vars[val as usize].unwrap());
                            let addr = b.ins().iadd(data, idx);
                            b.ins().store(MachMemFlags::trusted(), v, addr, 0);
                        }
                        LocalElemKind::I32 => {
                            let v = use_i32!(val);
                            let off = b.ins().ishl_imm_s(idx, 2);
                            let addr = b.ins().iadd(data, off);
                            b.ins().store(MachMemFlags::trusted(), v, addr, 0);
                        }
                        LocalElemKind::Unknown => {
                            unreachable!("excluded by analyze_i32_array_body")
                        }
                    }
                }
                Instr::Jump { target } => {
                    let back_loop = arr_scratch.backedge_loop[pc];
                    if back_loop != u32::MAX {
                        let lp = &arr_scratch.loops[back_loop as usize];
                        let iv_v = use_i32!(lp.iv);
                        let cond = match lp.limit {
                            CountedLoopLimit::Const(imm) => {
                                b.ins()
                                    .icmp_imm_s(IntCC::SignedLessThan, iv_v, i64::from(imm))
                            }
                            CountedLoopLimit::Reg(r) | CountedLoopLimit::ArrLen { reg: r, .. } => {
                                let lv = use_i32!(r);
                                let cc = if lp.inclusive {
                                    IntCC::SignedLessThanOrEqual
                                } else {
                                    IntCC::SignedLessThan
                                };
                                b.ins().icmp(cc, iv_v, lv)
                            }
                        };
                        if cur_feasible {
                            taken_bounds.clear();
                            taken_bounds.extend_from_slice(cur_bounds);
                            let exit_feasible = match (lp.limit, lp.inclusive) {
                                (
                                    CountedLoopLimit::Reg(r)
                                    | CountedLoopLimit::ArrLen { reg: r, .. },
                                    false,
                                ) => refine_ge(taken_bounds, lp.iv, r),
                                (
                                    CountedLoopLimit::Reg(r)
                                    | CountedLoopLimit::ArrLen { reg: r, .. },
                                    true,
                                ) => refine_gt(taken_bounds, lp.iv, r),
                                (CountedLoopLimit::Const(imm), false) => {
                                    refine_ge_imm(taken_bounds, lp.iv, imm as i16)
                                }
                                (CountedLoopLimit::Const(_), true) => unreachable!(),
                            };
                            if exit_feasible {
                                merge_target_bounds(
                                    lp.exit_pc,
                                    taken_bounds,
                                    &plan.target_slot,
                                    block_bounds,
                                    block_init,
                                    num_regs,
                                );
                            }
                        }
                        let body_blk = lp.body_block.unwrap();
                        let exit_blk = pc_blocks[lp.exit_pc].unwrap();
                        b.ins().brif(cond, body_blk, &[], exit_blk, &[]);
                        break;
                    }
                    let target_pc = target as usize;
                    if cur_feasible && target_pc > pc {
                        merge_target_bounds(
                            target_pc,
                            cur_bounds,
                            &plan.target_slot,
                            block_bounds,
                            block_init,
                            num_regs,
                        );
                    }
                    b.ins().jump(pc_blocks[target_pc].unwrap(), &[]);
                    break;
                }
                Instr::JumpIfFalse { cond, target } => {
                    let target_pc = target as usize;
                    let is_i32_cond = state[cond as usize] == I32ArrRegTy::I32;
                    if cur_feasible {
                        if target_pc > pc {
                            taken_bounds.clear();
                            taken_bounds.extend_from_slice(cur_bounds);
                            let taken_ok = if is_i32_cond {
                                let cb = taken_bounds[cond as usize];
                                if cb.min <= 0 && cb.max >= 0 {
                                    taken_bounds[cond as usize] = I32Range::constant(0);
                                    true
                                } else {
                                    false
                                }
                            } else {
                                true
                            };
                            if taken_ok {
                                merge_target_bounds(
                                    target_pc,
                                    taken_bounds,
                                    &plan.target_slot,
                                    block_bounds,
                                    block_init,
                                    num_regs,
                                );
                            }
                        }
                        if is_i32_cond && cur_bounds[cond as usize] == I32Range::constant(0) {
                            cur_feasible = false;
                            cur_bounds.fill(I32Range::TOP);
                        }
                    }
                    let truthy = match state[cond as usize] {
                        I32ArrRegTy::Bool => b.use_var(bool_vars[cond as usize].unwrap()),
                        I32ArrRegTy::I32 => {
                            let v = use_i32!(cond);
                            b.ins().icmp_imm_s(IntCC::NotEqual, v, 0)
                        }
                        _ => unreachable!("excluded by analyze_i32_array_body"),
                    };
                    let tgt = pc_blocks[target_pc].unwrap();
                    let next_pc = pc + 1;
                    if plan.target_slot[next_pc] != u32::MAX {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                cur_bounds,
                                &plan.target_slot,
                                block_bounds,
                                block_init,
                                num_regs,
                            );
                        }
                        b.ins()
                            .brif(truthy, pc_blocks[next_pc].unwrap(), &[], tgt, &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(truthy, fall, &[], tgt, &[]);
                    b.switch_to_block(fall);
                }
                Instr::JumpIfTrue { cond, target } => {
                    let target_pc = target as usize;
                    let is_i32_cond = state[cond as usize] == I32ArrRegTy::I32;
                    if cur_feasible {
                        if target_pc > pc {
                            let taken_ok = !(is_i32_cond
                                && cur_bounds[cond as usize] == I32Range::constant(0));
                            if taken_ok {
                                merge_target_bounds(
                                    target_pc,
                                    cur_bounds,
                                    &plan.target_slot,
                                    block_bounds,
                                    block_init,
                                    num_regs,
                                );
                            }
                        }
                        if is_i32_cond {
                            let cb = cur_bounds[cond as usize];
                            if cb.min <= 0 && cb.max >= 0 {
                                cur_bounds[cond as usize] = I32Range::constant(0);
                            } else {
                                cur_feasible = false;
                                cur_bounds.fill(I32Range::TOP);
                            }
                        }
                    }
                    let truthy = match state[cond as usize] {
                        I32ArrRegTy::Bool => b.use_var(bool_vars[cond as usize].unwrap()),
                        I32ArrRegTy::I32 => {
                            let v = use_i32!(cond);
                            b.ins().icmp_imm_s(IntCC::NotEqual, v, 0)
                        }
                        _ => unreachable!("excluded by analyze_i32_array_body"),
                    };
                    let tgt = pc_blocks[target_pc].unwrap();
                    let next_pc = pc + 1;
                    if plan.target_slot[next_pc] != u32::MAX {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                cur_bounds,
                                &plan.target_slot,
                                block_bounds,
                                block_init,
                                num_regs,
                            );
                        }
                        b.ins()
                            .brif(truthy, tgt, &[], pc_blocks[next_pc].unwrap(), &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(truthy, tgt, &[], fall, &[]);
                    b.switch_to_block(fall);
                }
                Instr::LtJumpFalse { lhs, rhs, target } => {
                    let target_pc = target as usize;
                    if cur_feasible {
                        if target_pc > pc {
                            taken_bounds.clear();
                            taken_bounds.extend_from_slice(cur_bounds);
                            if refine_ge(taken_bounds, lhs, rhs) {
                                merge_target_bounds(
                                    target_pc,
                                    taken_bounds,
                                    &plan.target_slot,
                                    block_bounds,
                                    block_init,
                                    num_regs,
                                );
                            }
                        }
                        if !refine_lt(cur_bounds, lhs, rhs) {
                            cur_feasible = false;
                            cur_bounds.fill(I32Range::TOP);
                        }
                    }
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    let cond = b.ins().icmp(IntCC::SignedLessThan, a, c);
                    let tgt = pc_blocks[target_pc].unwrap();
                    let next_pc = pc + 1;
                    if plan.target_slot[next_pc] != u32::MAX {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                cur_bounds,
                                &plan.target_slot,
                                block_bounds,
                                block_init,
                                num_regs,
                            );
                        }
                        b.ins()
                            .brif(cond, pc_blocks[next_pc].unwrap(), &[], tgt, &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(cond, fall, &[], tgt, &[]);
                    b.switch_to_block(fall);
                }
                Instr::LeJumpFalse { lhs, rhs, target } => {
                    let target_pc = target as usize;
                    if cur_feasible {
                        if target_pc > pc {
                            taken_bounds.clear();
                            taken_bounds.extend_from_slice(cur_bounds);
                            if refine_gt(taken_bounds, lhs, rhs) {
                                merge_target_bounds(
                                    target_pc,
                                    taken_bounds,
                                    &plan.target_slot,
                                    block_bounds,
                                    block_init,
                                    num_regs,
                                );
                            }
                        }
                        if !refine_le(cur_bounds, lhs, rhs) {
                            cur_feasible = false;
                            cur_bounds.fill(I32Range::TOP);
                        }
                    }
                    let a = use_i32!(lhs);
                    let c = use_i32!(rhs);
                    let cond = b.ins().icmp(IntCC::SignedLessThanOrEqual, a, c);
                    let tgt = pc_blocks[target_pc].unwrap();
                    let next_pc = pc + 1;
                    if plan.target_slot[next_pc] != u32::MAX {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                cur_bounds,
                                &plan.target_slot,
                                block_bounds,
                                block_init,
                                num_regs,
                            );
                        }
                        b.ins()
                            .brif(cond, pc_blocks[next_pc].unwrap(), &[], tgt, &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(cond, fall, &[], tgt, &[]);
                    b.switch_to_block(fall);
                }
                Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                    let target_pc = target as usize;
                    if cur_feasible {
                        if target_pc > pc {
                            taken_bounds.clear();
                            taken_bounds.extend_from_slice(cur_bounds);
                            if refine_ge_imm(taken_bounds, lhs, imm) {
                                merge_target_bounds(
                                    target_pc,
                                    taken_bounds,
                                    &plan.target_slot,
                                    block_bounds,
                                    block_init,
                                    num_regs,
                                );
                            }
                        }
                        if !refine_lt_imm(cur_bounds, lhs, imm) {
                            cur_feasible = false;
                            cur_bounds.fill(I32Range::TOP);
                        }
                    }
                    let a = use_i32!(lhs);
                    let cond = b.ins().icmp_imm_s(IntCC::SignedLessThan, a, i64::from(imm));
                    let tgt = pc_blocks[target_pc].unwrap();
                    let next_pc = pc + 1;
                    if plan.target_slot[next_pc] != u32::MAX {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                cur_bounds,
                                &plan.target_slot,
                                block_bounds,
                                block_init,
                                num_regs,
                            );
                        }
                        b.ins()
                            .brif(cond, pc_blocks[next_pc].unwrap(), &[], tgt, &[]);
                        break;
                    }
                    let fall = b.create_block();
                    b.ins().brif(cond, fall, &[], tgt, &[]);
                    b.switch_to_block(fall);
                }
                Instr::Return { val } => {
                    let v = use_i32!(val);
                    if let Some(rb) = ret_block {
                        b.ins().jump(rb, &[v.into()]);
                    } else {
                        emit_free_all(&mut b);
                        let ret64 = b.ins().uextend(types::I64, v);
                        b.ins().return_(&[ret64]);
                    }
                    break;
                }
                Instr::Nop | Instr::ToElemKey { .. } => {}
                _ => unreachable!("excluded by analyze_i32_array_body"),
            }
            pc += 1;
        }
    }

    if let Some(rb) = ret_block {
        b.switch_to_block(rb);
        let ret_i32 = b.block_params(rb)[0];
        emit_free_all(&mut b);
        let ret64 = b.ins().uextend(types::I64, ret_i32);
        b.ins().return_(&[ret64]);
    }

    b.switch_to_block(deopt_block);
    emit_free_all(&mut b);
    let sentinel = b.ins().iconst(types::I64, I32_DEOPT_SENTINEL);
    b.ins().return_(&[sentinel]);

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
    Ok(())
}

#[cfg(all(test, feature = "jit"))]
pub(crate) fn lower_i32_array_ir(compiled: &CompiledModule, proto_id: usize) -> String {
    use cranelift_object::{ObjectBuilder, ObjectModule};

    let proto = &compiled.functions[proto_id];
    let plan = analyze_i32_array_body(compiled, proto_id as u32, proto)
        .expect("proto must be i32-array eligible");
    let isa = build_host_isa(true).unwrap();
    let ptr_ty = isa.pointer_type();
    let builder =
        ObjectBuilder::new(isa, "ir_test", cranelift_module::default_libcall_names()).unwrap();
    let mut obj = ObjectModule::new(builder);
    let mut sig = obj.make_signature();
    for _ in 0..proto.arity {
        sig.params.push(AbiParam::new(types::I32));
    }
    sig.returns.push(AbiParam::new(types::I64));
    let mut scratch = CompilerScratch::new();
    scratch.ctx.func.signature = sig;
    let mut bridge = ModuleBridge(&mut obj);
    let mut helpers = HelperTable::new(&bridge, ptr_ty);
    lower_i32_array_function(
        compiled,
        proto,
        &plan,
        &mut helpers,
        &mut bridge,
        &mut scratch,
        ptr_ty,
    )
    .unwrap();
    scratch.ctx.func.display().to_string()
}

/// Computes the maximum stack-passed argument count across all instructions in `proto`.
fn max_stack_args(proto: &FunctionProto) -> u32 {
    let mut max_args: u32 = 0;
    for &instr in &proto.code {
        match instr {
            Instr::Call { argc, .. }
            | Instr::DirectEval { argc, .. }
            | Instr::CallKnown { argc, .. } => max_args = max_args.max(u32::from(argc)),
            Instr::Construct { argc, .. } if argc > 2 => {
                max_args = max_args.max(u32::from(argc));
            }
            Instr::CallMethod { argc, .. } if argc > 1 => {
                max_args = max_args.max(u32::from(argc));
            }
            Instr::NewArray { count, .. } => max_args = max_args.max(u32::from(count)),
            _ => {}
        }
    }
    max_args
}

/// Conservative upper bound on the native host stack bytes consumed by one
/// activation of `proto` (its `args_slot`, optional `RootFrame`, Cranelift
/// register spills, and helper-dispatch trampoline frame).
pub(crate) fn estimate_native_frame_bytes(proto: &FunctionProto) -> u32 {
    const FIXED_OVERHEAD_BYTES: u32 = 1024;
    let args_slot_bytes = max_stack_args(proto).saturating_mul(8);
    let root_frame_bytes = if proto
        .code
        .iter()
        .enumerate()
        .any(|(pc, &instr)| may_gc(pc, instr))
    {
        (core::mem::size_of::<NativeRootFrame>() as u32).saturating_add(
            u32::from(proto.num_regs)
                .saturating_add(1)
                .saturating_mul(8),
        )
    } else {
        0
    };
    let spill_bytes = u32::from(proto.num_regs).saturating_mul(24);
    FIXED_OVERHEAD_BYTES
        .saturating_add(args_slot_bytes)
        .saturating_add(root_frame_bytes)
        .saturating_add(spill_bytes)
}

/// GC root frame for the coerced `this` of a non-strict function.
///
/// The caller roots only the `this` value that it passes. When ToObject converts
/// a primitive to a new wrapper object, the function links this one-slot frame,
/// so that the wrapper stays rooted until the function returns. The frame is
/// linked only on that cold path; [`RootFrame::unlink`] removes it on return.
struct ThisRoot {
    slot: StackSlot,
    head: Value,
    entry_head: Value,
}

impl ThisRoot {
    /// Reads the root frame list head at function entry and reserves the frame.
    fn new(b: &mut FunctionBuilder<'_>, ctx: Value, ptr_ty: types::Type) -> Self {
        let head_offset = 7 * ptr_ty.bytes() as i32;
        let head = b
            .ins()
            .load(ptr_ty, MachMemFlags::trusted(), ctx, head_offset);
        let entry_head = b.ins().load(ptr_ty, MachMemFlags::trusted(), head, 0);
        let slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            RootFrame::HEADER as u32 + 8,
            3,
        ));
        Self {
            slot,
            head,
            entry_head,
        }
    }

    /// Links the frame with `value` as its only root.
    fn link(&self, b: &mut FunctionBuilder<'_>, value: Value, ptr_ty: types::Type) {
        b.ins()
            .stack_store(ptr_ty, self.entry_head, self.slot, RootFrame::PREV);
        let len = b.ins().iconst(ptr_ty, 1);
        b.ins().stack_store(ptr_ty, len, self.slot, RootFrame::LEN);
        b.ins()
            .stack_store(ptr_ty, value, self.slot, RootFrame::HEADER);
        let addr = b.ins().stack_addr(ptr_ty, self.slot, 0);
        b.ins().store(MachMemFlags::trusted(), addr, self.head, 0);
    }
}

fn max_call_roots_for_proto(
    proto: &FunctionProto,
    call_roots: Option<&RegSetTable>,
    num_regs: usize,
) -> usize {
    call_roots.map_or(0, |table| {
        proto
            .code
            .iter()
            .enumerate()
            .filter(|&(pc, &instr)| may_gc(pc, instr))
            .map(|(pc, _)| table.count_row(pc, num_regs))
            .max()
            .unwrap_or(0)
    })
}

/// Returns `true` if lowering `proto` allocates and links a [`RootFrame`].
#[cfg(all(test, feature = "jit"))]
pub(crate) fn needs_root_frame(compiled: &CompiledModule, proto: &FunctionProto) -> bool {
    let may_gc_any = proto
        .code
        .iter()
        .enumerate()
        .any(|(pc, &instr)| may_gc(pc, instr));
    if !may_gc_any {
        return false;
    }
    let mut liveness = LivenessScratch::default();
    let (call_roots, _) = liveness.analyze(proto, &compiled.constants, true, false);
    max_call_roots_for_proto(proto, call_roots, proto.num_regs as usize) > 0
}

#[allow(clippy::too_many_arguments)]
fn lower_function(
    compiled: &CompiledModule,
    proto_id: u32,
    proto: &FunctionProto,
    fn_ids: &[Option<ClFuncId>],
    direct_twins: &[Option<DirectTwin>],
    poll_calls: bool,
    i32_twin: Option<ClFuncId>,
    cold_fallback: bool,
    called_in_loop_or_escaped: bool,
    helpers: &mut HelperTable,
    cl_module: &mut dyn ClModule,
    scratch: &mut CompilerScratch,
    ptr_ty: types::Type,
) -> Result<(), String> {
    let mut b = FunctionBuilder::new(&mut scratch.ctx.func, &mut scratch.fb_ctx);
    let little_endian = cl_module.isa().endianness() == Endianness::Little;
    let i32_twin_ref = i32_twin.map(|id| cl_module.declare_func_in_func(id, b.func));

    let mut refs = FuncRefs::new(helpers, fn_ids, cl_module, &mut scratch.direct_refs);
    let pc_blocks = &mut scratch.pc_blocks;

    let max_args = max_stack_args(proto);
    let args_slot: Option<StackSlot> = if max_args > 0 {
        Some(b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            max_args * 8,
            3,
        )))
    } else {
        None
    };

    pc_blocks.clear();
    pc_blocks.resize(proto.code.len() + 1, None);
    let entry_block = b.create_block();
    for &instr in &proto.code {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            if t >= pc_blocks.len() {
                pc_blocks.resize(t + 1, None);
            }
            pc_blocks[t].get_or_insert_with(|| b.create_block());
        }
    }
    let mut exc_block: Option<Block> = None;
    let uses_floats = proto_uses_floats(compiled, proto);
    // When `cold_fallback` is true (one-shot top-level scripts without loops or
    // pure field-initializer constructors intercepted at runtime), emit direct
    // helper calls to keep codegen and object size lean.
    let has_loop = has_backward_jump(proto);
    let in_loop: &[bool] = if !cold_fallback && has_loop && !called_in_loop_or_escaped {
        scratch.loop_membership.compute(proto)
    } else {
        &[]
    };
    let use_loop_cold_sites = !in_loop.is_empty();

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let params_slice = b.block_params(entry_block);
    let mut entry_params = [params_slice[0]; 3 + MAX_DIRECT_ARITY as usize];
    entry_params[..params_slice.len()].copy_from_slice(params_slice);
    let ctx_val = entry_params[0];
    let this_val = entry_params[1];
    let upval_offsets: Vec<Option<Value>> = if !proto.upvalues.is_empty() {
        let upvals_ptr = entry_params[2 + proto.arity as usize];
        let mut used = vec![false; proto.upvalues.len()];
        for &instr in &proto.code {
            match instr {
                Instr::GetUpval { idx, .. } | Instr::SetUpval { idx, .. } => {
                    used[idx as usize] = true;
                }
                _ => {}
            }
        }
        // Snapshot immutable `UpvalueId` byte offsets (`uid * 8`) at function
        // entry before any allocation or JS call can reallocate `Heap::closures`
        // (and invalidate inline `SmallVec` storage behind `upvals_ptr`).
        used.into_iter()
            .enumerate()
            .map(|(idx, is_used)| {
                if !is_used {
                    return None;
                }
                let uid = b.ins().load(
                    types::I32,
                    MachMemFlags::trusted(),
                    upvals_ptr,
                    (idx as i32) * 4,
                );
                let uid_ext = if ptr_ty == types::I64 {
                    b.ins().uextend(types::I64, uid)
                } else {
                    uid
                };
                Some(b.ins().ishl_imm_s(uid_ext, 3))
            })
            .collect()
    } else {
        Vec::new()
    };

    // Fast prologue: if this function has an unboxed twin and all arguments
    // match its numeric domain, execute the unboxed native twin immediately.
    // Only split an `init_block` when a twin prologue branches to it.
    if let Some(twin_ref) = i32_twin_ref {
        let init_block = b.create_block();
        let mut all_int = emit_is_i32(&mut b, entry_params[2]);
        for i in 1..proto.arity as usize {
            let ok = emit_is_i32(&mut b, entry_params[2 + i]);
            all_int = b.ins().band(all_int, ok);
        }
        let fast_call_blk = b.create_block();
        b.ins().brif(all_int, fast_call_blk, &[], init_block, &[]);

        b.switch_to_block(fast_call_blk);
        let mut i32_args = [ctx_val; MAX_DIRECT_ARITY as usize];
        for i in 0..proto.arity as usize {
            i32_args[i] = b.ins().ireduce(types::I32, entry_params[2 + i]);
        }
        let call = b.ins().call(twin_ref, &i32_args[..proto.arity as usize]);
        let raw = b.inst_results(call)[0];
        let is_deopt = b.ins().icmp_imm_s(IntCC::SignedLessThan, raw, 0);
        let ret_fast_blk = b.create_block();
        b.ins().brif(is_deopt, init_block, &[], ret_fast_blk, &[]);

        b.switch_to_block(ret_fast_blk);
        let boxed = b.ins().bor_imm_s(raw, INT_TAG as i64);
        b.ins().return_(&[boxed]);

        b.switch_to_block(init_block);
    }

    let may_gc_any = proto
        .code
        .iter()
        .enumerate()
        .any(|(pc, &instr)| may_gc(pc, instr));

    // `CoerceThis` (ECMA-262 OrdinaryCallBindThis for a non-strict function) is the first
    // instruction, so bind the coerced `this` once here. Only a `this` that is not an object
    // calls the runtime. A function that can collect garbage roots the result there.
    let mut this_root = None;
    let this_val = if proto.code.contains(&Instr::CoerceThis) {
        let root = may_gc_any.then(|| ThisRoot::new(&mut b, ctx_val, ptr_ty));
        let rel = b
            .ins()
            .iadd_imm_s(this_val, (OBJECT_TAG as i64).wrapping_neg());
        let is_object = b.ins().icmp_imm_s(
            IntCC::UnsignedLessThan,
            rel,
            (SYMBOL_TAG - OBJECT_TAG) as i64,
        );
        let coerce_blk = b.create_block();
        b.set_cold_block(coerce_blk);
        let bound_blk = b.create_block();
        let bound_this = b.append_block_param(bound_blk, types::I64);
        b.ins()
            .brif(is_object, bound_blk, &[this_val.into()], coerce_blk, &[]);
        b.switch_to_block(coerce_blk);
        let h = refs.helper(b.func, Helper::CoerceThis)?;
        let call = b.ins().call(h, &[ctx_val, this_val]);
        let coerced = b.inst_results(call)[0];
        if let Some(root) = &root {
            root.link(&mut b, coerced, ptr_ty);
        }
        b.ins().jump(bound_blk, &[coerced.into()]);
        b.switch_to_block(bound_blk);
        this_root = root.map(|root| (root.head, root.entry_head));
        bound_this
    } else {
        this_val
    };

    let undef_val = b
        .ins()
        .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64);
    scratch.vars.clear();
    scratch.vars.reserve(proto.num_regs as usize);
    for r in 0..proto.num_regs {
        let var = b.declare_var(types::I64);
        let init = if r < proto.arity {
            entry_params[2 + r as usize]
        } else {
            undef_val
        };
        b.def_var(var, init);
        scratch.vars.push(var);
    }
    let vars: &[Variable] = scratch.vars.as_slice();

    let need_live_out = has_fusable_cond_branch(&proto.code, pc_blocks);
    let (call_roots, live_out) =
        scratch
            .liveness
            .analyze(proto, &compiled.constants, may_gc_any, need_live_out);
    let known = &mut scratch.known_vals;
    let scan_known = &mut scratch.fused_obj_known;
    if cold_fallback {
        known.clear();
    } else {
        known.analyze(proto, &compiled.constants, pc_blocks);
        known.load_block_entry(0);
    }
    let max_call_roots = max_call_roots_for_proto(proto, call_roots, vars.len());
    let roots = RootFrame::new(
        &mut b,
        call_roots,
        max_call_roots,
        this_root,
        vars,
        &mut scratch.root_values,
        ptr_ty,
    );
    roots.link(&mut b, ctx_val);

    let ptr_bytes = ptr_ty.bytes() as i32;
    let consts_ptr_offset = 2 * ptr_bytes;
    let fast_arrays_offset = 4 * ptr_bytes;
    let fast_objects_offset = 5 * ptr_bytes;
    let ics_ptrs_offset = 6 * ptr_bytes;
    let upvalues_ptr_offset = 10 * ptr_bytes;

    // Cache this function's IC table pointer once at function entry only when
    // at least one hot property IC site exists (IC slice never moves!).
    let fn_ics_ptr = if function_has_hot_prop_ic(compiled, proto, cold_fallback, has_loop, in_loop)
    {
        let ics_table_base =
            b.ins()
                .load(ptr_ty, MachMemFlags::trusted(), ctx_val, ics_ptrs_offset);
        Some(b.ins().load(
            ptr_ty,
            MachMemFlags::trusted(),
            ics_table_base,
            (proto_id as i32) * ptr_bytes,
        ))
    } else {
        None
    };

    // Only split a dedicated `body_block` when PC 0 is a jump target so loops
    // jumping back to PC 0 do not re-run register init or root-frame linking.
    if let Some(body_block) = pc_blocks[0] {
        b.ins().jump(body_block, &[]);
        b.switch_to_block(body_block);
    }

    let mut terminated = false;
    let mut cached_upvalues_base: Option<Value> = None;
    let mut active_fused: Option<ActiveFusedObj> = None;
    let code_len = proto.code.len();
    let mut pc = 0usize;

    while pc < code_len {
        let instr = proto.code[pc];
        if pc > 0
            && let Some(blk) = pc_blocks[pc]
        {
            debug_assert!(active_fused.is_none());
            if !terminated {
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            if !cold_fallback {
                known.load_block_entry(pc);
            }
            cached_upvalues_base = None;
            terminated = false;
        }
        if terminated {
            pc += 1;
            continue;
        }
        let cold_site = cold_fallback || (use_loop_cold_sites && !in_loop[pc]);

        // Fuse `Lt`/`Le`/`Gt`/`Ge`/`StrictEq`/`StrictNe`/`Not` followed by
        // `JumpIfFalse`/`JumpIfTrue` on a dead destination register directly
        // into a conditional branch without boxing a JS boolean.
        if active_fused.is_none() && pc + 1 < code_len && pc_blocks[pc + 1].is_none() {
            let branch = match proto.code[pc + 1] {
                Instr::JumpIfFalse { cond, target } => Some((cond, target, false)),
                Instr::JumpIfTrue { cond, target } => Some((cond, target, true)),
                _ => None,
            };
            if let Some((cond_reg, target, jump_if_true)) = branch {
                let dst = match instr {
                    Instr::Lt { dst, .. }
                    | Instr::Le { dst, .. }
                    | Instr::Gt { dst, .. }
                    | Instr::Ge { dst, .. }
                    | Instr::StrictEq { dst, .. }
                    | Instr::StrictNe { dst, .. }
                    | Instr::Not { dst, .. } => Some(dst),
                    _ => None,
                };
                if dst == Some(cond_reg) && !live_out.contains_or_unknown(pc + 1, cond_reg) {
                    let tgt = pc_blocks[target as usize].unwrap();
                    let is_backedge = target as usize <= pc + 1;
                    let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                    let (fall, fall_is_pc_block) =
                        next_fall_block(&mut b, pc_blocks, pc + 2, code_len);
                    let (when_true, when_false) = if jump_if_true {
                        (branch_tgt, fall)
                    } else {
                        (fall, branch_tgt)
                    };
                    if may_run_js(instr) {
                        roots.begin(&mut b, pc, instr);
                    }
                    match instr {
                        Instr::Lt { lhs, rhs, .. } => {
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_site {
                                let h = refs.helper(b.func, Helper::Lt)?;
                                let cond = emit_relational_cmp(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    h,
                                );
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else if uses_floats {
                                emit_float_cmp_br(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    FloatCC::LessThan,
                                    &mut refs,
                                    Helper::Lt,
                                    when_true,
                                    when_false,
                                )?;
                            } else {
                                emit_int_cmp_br(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    IntCC::SignedLessThan,
                                    &mut refs,
                                    Helper::Lt,
                                    when_true,
                                    when_false,
                                )?;
                            }
                        }
                        Instr::Le { lhs, rhs, .. } => {
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_site {
                                let h = refs.helper(b.func, Helper::Le)?;
                                let cond = emit_relational_cmp(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    h,
                                );
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else if uses_floats {
                                emit_float_cmp_br(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    FloatCC::LessThanOrEqual,
                                    &mut refs,
                                    Helper::Le,
                                    when_true,
                                    when_false,
                                )?;
                            } else {
                                emit_int_cmp_br(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    IntCC::SignedLessThanOrEqual,
                                    &mut refs,
                                    Helper::Le,
                                    when_true,
                                    when_false,
                                )?;
                            }
                        }
                        Instr::Gt { lhs, rhs, .. } => {
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_site {
                                let h = refs.helper(b.func, Helper::Gt)?;
                                let cond = emit_relational_cmp(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    h,
                                );
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else if uses_floats {
                                emit_float_cmp_br(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    FloatCC::GreaterThan,
                                    &mut refs,
                                    Helper::Gt,
                                    when_true,
                                    when_false,
                                )?;
                            } else {
                                emit_int_cmp_br(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    IntCC::SignedGreaterThan,
                                    &mut refs,
                                    Helper::Gt,
                                    when_true,
                                    when_false,
                                )?;
                            }
                        }
                        Instr::Ge { lhs, rhs, .. } => {
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_site {
                                let h = refs.helper(b.func, Helper::Ge)?;
                                let cond = emit_relational_cmp(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    h,
                                );
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else if uses_floats {
                                emit_float_cmp_br(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    FloatCC::GreaterThanOrEqual,
                                    &mut refs,
                                    Helper::Ge,
                                    when_true,
                                    when_false,
                                )?;
                            } else {
                                emit_int_cmp_br(
                                    &mut b,
                                    &roots,
                                    &mut exc_block,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    IntCC::SignedGreaterThanOrEqual,
                                    &mut refs,
                                    Helper::Ge,
                                    when_true,
                                    when_false,
                                )?;
                            }
                        }
                        Instr::StrictEq { lhs, rhs, .. } => {
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_site {
                                let h = refs.helper(b.func, Helper::StrictEq)?;
                                let cond = emit_cold_cmp(&mut b, ctx_val, a, c, h);
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else {
                                emit_strict_eq_br(
                                    &mut b,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    &mut refs,
                                    when_true,
                                    when_false,
                                )?;
                            }
                        }
                        Instr::StrictNe { lhs, rhs, .. } => {
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_site {
                                let h = refs.helper(b.func, Helper::StrictEq)?;
                                let cond = emit_cold_cmp(&mut b, ctx_val, a, c, h);
                                b.ins().brif(cond, when_false, &[], when_true, &[]);
                            } else {
                                emit_strict_eq_br(
                                    &mut b,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    &mut refs,
                                    when_false,
                                    when_true,
                                )?;
                            }
                        }
                        Instr::Not { src, .. } => {
                            let h = refs.helper(b.func, Helper::ToBoolean)?;
                            let a = b.use_var(vars[src as usize]);
                            if cold_site {
                                let truthy = emit_cold_to_bool(&mut b, ctx_val, a, h);
                                b.ins().brif(truthy, when_false, &[], when_true, &[]);
                            } else {
                                emit_to_bool_br(&mut b, ctx_val, a, h, when_false, when_true);
                            }
                        }
                        _ => unreachable!(),
                    }
                    if is_backedge {
                        b.switch_to_block(branch_tgt);
                        roots.begin(&mut b, pc + 1, proto.code[pc + 1]);
                        emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                    }
                    if !cold_fallback {
                        known.step(instr, &compiled.constants);
                    }
                    if fall_is_pc_block {
                        terminated = true;
                    } else {
                        b.switch_to_block(fall);
                    }
                    cached_upvalues_base = None;
                    pc += 2;
                    continue;
                }
            }
        }

        let is_fused_def = active_fused
            .as_ref()
            .is_some_and(|f| f.def_pcs[f.next_idx as usize] == pc);
        if is_fused_def {
            roots.skip(pc, instr);
        } else if cold_fallback
            || is_backward_jump(pc, instr)
            || instr_may_run_js_with_known(instr, known)
        {
            debug_assert!(active_fused.is_none());
            roots.begin(&mut b, pc, instr);
        } else {
            roots.skip(pc, instr);
        }

        match instr {
            Instr::LoadConst { dst, idx } => {
                let val = match compiled.constants[idx as usize] {
                    ConstValue::Int(i) => b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(i).raw_bits() as i64),
                    ConstValue::Float(f) => b
                        .ins()
                        .iconst(types::I64, JsValue::from_f64(f).raw_bits() as i64),
                    ConstValue::Bool(v) => b
                        .ins()
                        .iconst(types::I64, JsValue::from_bool(v).raw_bits() as i64),
                    ConstValue::Null => b.ins().iconst(types::I64, JsValue::NULL.raw_bits() as i64),
                    ConstValue::Undefined => b
                        .ins()
                        .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64),
                    ConstValue::Str(_) | ConstValue::Utf16(_) | ConstValue::BigInt(_) => {
                        let base_ptr = b.ins().load(
                            ptr_ty,
                            MachMemFlags::trusted(),
                            ctx_val,
                            consts_ptr_offset,
                        );
                        b.ins().load(
                            types::I64,
                            MachMemFlags::trusted(),
                            base_ptr,
                            (idx as i32) * 8,
                        )
                    }
                };
                b.def_var(vars[dst as usize], val);
            }
            Instr::LoadInt { dst, imm } => {
                let val = b
                    .ins()
                    .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
                b.def_var(vars[dst as usize], val);
            }
            Instr::LoadUndef { dst } => {
                let val = b
                    .ins()
                    .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64);
                b.def_var(vars[dst as usize], val);
            }
            Instr::LoadNull { dst } => {
                let val = b.ins().iconst(types::I64, JsValue::NULL.raw_bits() as i64);
                b.def_var(vars[dst as usize], val);
            }
            Instr::LoadTrue { dst } => {
                let val = b.ins().iconst(types::I64, JsValue::TRUE.raw_bits() as i64);
                b.def_var(vars[dst as usize], val);
            }
            Instr::LoadFalse { dst } => {
                let val = b.ins().iconst(types::I64, JsValue::FALSE.raw_bits() as i64);
                b.def_var(vars[dst as usize], val);
            }
            Instr::LoadThis { dst } => {
                b.def_var(vars[dst as usize], this_val);
            }
            // Bound at function entry.
            Instr::CoerceThis => {}
            Instr::Move { dst, src } => {
                let v = b.use_var(vars[src as usize]);
                b.def_var(vars[dst as usize], v);
            }
            Instr::GetGlobal { dst, name } => {
                let h = refs.helper(b.func, Helper::GetGlobal)?;
                let name_v = b.ins().iconst(types::I32, name as i64);
                // Reading an accessor property of the global object runs its getter.
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, name_v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetGlobal { name, src } => {
                let h = refs.helper(b.func, Helper::SetGlobal)?;
                let name_v = b.ins().iconst(types::I32, name as i64);
                let val = b.use_var(vars[src as usize]);
                let strict = b.ins().iconst(types::I32, i64::from(proto.strict));
                // Assigning to an accessor property of the global object runs its setter.
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, name_v, val, strict]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
            }
            Instr::InitGlobal { name, src } => {
                let h = refs.helper(b.func, Helper::InitGlobal)?;
                let name_v = b.ins().iconst(types::I32, name as i64);
                let val = b.use_var(vars[src as usize]);
                let strict = b.ins().iconst(types::I32, i64::from(proto.strict));
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, name_v, val, strict]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
            }
            Instr::DeclareGlobals { decls } => {
                let h = refs.helper(b.func, Helper::DeclareGlobals)?;
                let decls_v = b.ins().iconst(types::I32, decls as i64);
                let call = b.ins().call(h, &[ctx_val, decls_v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
            }
            Instr::Add { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let lk = known.get(lhs);
                let rk = known.get(rhs);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Add)?;
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else if lk.is_string() || rk.is_string() {
                    if lk.is_non_object_prim() && rk.is_non_object_prim() {
                        let h = refs.helper(
                            b.func,
                            if lk.is_string() {
                                Helper::AddStr
                            } else {
                                Helper::Add
                            },
                        )?;
                        let call = b.ins().call(h, &[ctx_val, a, c]);
                        b.inst_results(call)[0]
                    } else {
                        let h = refs.helper(b.func, Helper::Add)?;
                        if !lk.is_non_object_prim() && !rk.is_non_object_prim() {
                            roots.spill_if_object(&mut b, &[a, c]);
                        } else if !lk.is_non_object_prim() {
                            roots.spill_if_object(&mut b, &[a]);
                        } else {
                            roots.spill_if_object(&mut b, &[c]);
                        }
                        let call = b.ins().call(h, &[ctx_val, a, c]);
                        let r = b.inst_results(call)[0];
                        emit_exc_check(&mut b, r, &mut exc_block);
                        r
                    }
                } else if uses_floats {
                    emit_float_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        lk,
                        rk,
                        FloatArithOp::Add,
                        &mut refs,
                        Helper::Add,
                        &mut exc_block,
                    )?
                } else {
                    emit_int_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        lk,
                        rk,
                        IntArithOp::Add,
                        &mut refs,
                        Helper::Add,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::AddIntImm { dst, lhs, imm } => {
                let a = b.use_var(vars[lhs as usize]);
                let lk = known.get(lhs);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Add)?;
                    let boxed_imm = b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(imm as i32).raw_bits() as i64);
                    emit_cold_binop(&mut b, &roots, ctx_val, a, boxed_imm, h, &mut exc_block)
                } else if lk.is_string() {
                    let h = refs.helper(b.func, Helper::AddStr)?;
                    let boxed_imm = b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(imm as i32).raw_bits() as i64);
                    let call = b.ins().call(h, &[ctx_val, a, boxed_imm]);
                    b.inst_results(call)[0]
                } else if uses_floats {
                    emit_float_arith_imm(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        lk,
                        imm as i32,
                        true,
                        &mut refs,
                        Helper::Add,
                        &mut exc_block,
                    )?
                } else {
                    emit_int_arith_imm(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        lk,
                        imm as i32,
                        true,
                        &mut refs,
                        Helper::Add,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Sub { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let lk = known.get(lhs);
                let rk = known.get(rhs);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Sub)?;
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else if uses_floats {
                    emit_float_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        lk,
                        rk,
                        FloatArithOp::Sub,
                        &mut refs,
                        Helper::Sub,
                        &mut exc_block,
                    )?
                } else {
                    emit_int_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        lk,
                        rk,
                        IntArithOp::Sub,
                        &mut refs,
                        Helper::Sub,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::SubIntImm { dst, lhs, imm } => {
                let a = b.use_var(vars[lhs as usize]);
                let lk = known.get(lhs);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Sub)?;
                    let boxed_imm = b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(imm as i32).raw_bits() as i64);
                    emit_cold_binop(&mut b, &roots, ctx_val, a, boxed_imm, h, &mut exc_block)
                } else if uses_floats {
                    emit_float_arith_imm(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        lk,
                        imm as i32,
                        false,
                        &mut refs,
                        Helper::Sub,
                        &mut exc_block,
                    )?
                } else {
                    emit_int_arith_imm(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        lk,
                        imm as i32,
                        false,
                        &mut refs,
                        Helper::Sub,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Mul { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let lk = known.get(lhs);
                let rk = known.get(rhs);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Mul)?;
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else if uses_floats {
                    emit_float_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        lk,
                        rk,
                        FloatArithOp::Mul,
                        &mut refs,
                        Helper::Mul,
                        &mut exc_block,
                    )?
                } else {
                    emit_int_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        lk,
                        rk,
                        IntArithOp::Mul,
                        &mut refs,
                        Helper::Mul,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Div { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let lk = known.get(lhs);
                let rk = known.get(rhs);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Div)?;
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else {
                    emit_float_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        lk,
                        rk,
                        FloatArithOp::Div,
                        &mut refs,
                        Helper::Div,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Rem { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Rem)?;
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else {
                    emit_int_rem(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        &mut refs,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Pow { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Pow)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                if cold_site {
                    roots.spill(&mut b);
                } else {
                    roots.spill_if_object(&mut b, &[a, c]);
                }
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Neg { dst, src } => {
                let h = refs.helper(b.func, Helper::Neg)?;
                let a = b.use_var(vars[src as usize]);
                let res = if cold_site {
                    emit_cold_unop(&mut b, &roots, ctx_val, a, h, &mut exc_block)
                } else if uses_floats {
                    emit_float_neg(&mut b, &roots, ctx_val, a, h, &mut exc_block)
                } else {
                    roots.spill_if_object(&mut b, &[a]);
                    let call = b.ins().call(h, &[ctx_val, a]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, &mut exc_block);
                    r
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitNot { dst, src } => {
                let h = refs.helper(b.func, Helper::BitNot)?;
                let a = b.use_var(vars[src as usize]);
                let res = if cold_site {
                    emit_cold_unop(&mut b, &roots, ctx_val, a, h, &mut exc_block)
                } else {
                    emit_bitnot_fast(&mut b, &roots, ctx_val, a, h, &mut exc_block)
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitAnd { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::BitAnd)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_site {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else {
                    emit_bit_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        BitOp::And,
                        uses_floats,
                        h,
                        &mut exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitOr { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::BitOr)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_site {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else {
                    emit_bit_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        BitOp::Or,
                        uses_floats,
                        h,
                        &mut exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitXor { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::BitXor)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_site {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else {
                    emit_bit_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        BitOp::Xor,
                        uses_floats,
                        h,
                        &mut exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Shl { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Shl)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_site {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else {
                    emit_bit_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        BitOp::Shl,
                        uses_floats,
                        h,
                        &mut exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Shr { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Shr)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_site {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                } else {
                    emit_bit_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        BitOp::Shr,
                        uses_floats,
                        h,
                        &mut exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ushr { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Ushr)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                if cold_site {
                    roots.spill(&mut b);
                } else {
                    roots.spill_if_object(&mut b, &[a, c]);
                }
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Inc { reg } => {
                let a = b.use_var(vars[reg as usize]);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Inc)?;
                    emit_cold_unop(&mut b, &roots, ctx_val, a, h, &mut exc_block)
                } else {
                    emit_int_inc_dec(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        known.get(reg),
                        true,
                        &mut refs,
                        Helper::Inc,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[reg as usize], res);
            }
            Instr::Dec { reg } => {
                let a = b.use_var(vars[reg as usize]);
                let res = if cold_site {
                    let h = refs.helper(b.func, Helper::Dec)?;
                    emit_cold_unop(&mut b, &roots, ctx_val, a, h, &mut exc_block)
                } else {
                    emit_int_inc_dec(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        known.get(reg),
                        false,
                        &mut refs,
                        Helper::Dec,
                        &mut exc_block,
                    )?
                };
                b.def_var(vars[reg as usize], res);
            }
            Instr::ToNumber { dst, src } => {
                let h = refs.helper(b.func, Helper::ToNumber)?;
                let a = b.use_var(vars[src as usize]);
                if cold_site {
                    roots.spill(&mut b);
                } else {
                    roots.spill_if_object(&mut b, &[a]);
                }
                let call = b.ins().call(h, &[ctx_val, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::ToNumeric { dst, src } if !cold_fallback && known.get(src).is_number() => {
                let v = b.use_var(vars[src as usize]);
                b.def_var(vars[dst as usize], v);
            }
            Instr::ToNumeric { dst, src } => {
                let h = refs.helper(b.func, Helper::ToNumeric)?;
                let a = b.use_var(vars[src as usize]);
                if cold_site {
                    roots.spill(&mut b);
                } else {
                    roots.spill_if_object(&mut b, &[a]);
                }
                let call = b.ins().call(h, &[ctx_val, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::ToString { dst, src } => {
                let h = refs.helper(b.func, Helper::ToString)?;
                let a = b.use_var(vars[src as usize]);
                if cold_site {
                    roots.spill(&mut b);
                } else {
                    roots.spill_if_object(&mut b, &[a]);
                }
                let call = b.ins().call(h, &[ctx_val, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Not { dst, src } => {
                let h = refs.helper(b.func, Helper::ToBoolean)?;
                let a = b.use_var(vars[src as usize]);
                let truthy = if cold_site {
                    emit_cold_to_bool(&mut b, ctx_val, a, h)
                } else {
                    emit_to_bool(&mut b, ctx_val, a, h)
                };
                let t_val = b.ins().iconst(types::I64, JsValue::TRUE.raw_bits() as i64);
                let f_val = b.ins().iconst(types::I64, JsValue::FALSE.raw_bits() as i64);
                let res = b.ins().select(truthy, f_val, t_val);
                b.def_var(vars[dst as usize], res);
            }
            Instr::TypeOf { dst, src } => {
                let h = refs.helper(b.func, Helper::TypeOf)?;
                let a = b.use_var(vars[src as usize]);
                let call = b.ins().call(h, &[ctx_val, a]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::StrictEq { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_site {
                    let h = refs.helper(b.func, Helper::StrictEq)?;
                    emit_cold_cmp(&mut b, ctx_val, a, c, h)
                } else {
                    emit_strict_eq(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        &mut refs,
                    )?
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::StrictNe { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_site {
                    let h = refs.helper(b.func, Helper::StrictEq)?;
                    emit_cold_cmp(&mut b, ctx_val, a, c, h)
                } else {
                    emit_strict_eq(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        &mut refs,
                    )?
                };
                let t_val = b.ins().iconst(types::I64, JsValue::TRUE.raw_bits() as i64);
                let f_val = b.ins().iconst(types::I64, JsValue::FALSE.raw_bits() as i64);
                let res = b.ins().select(cond, f_val, t_val);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Eq { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Eq)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let eq = if cold_site {
                    emit_relational_cmp(&mut b, &roots, &mut exc_block, ctx_val, a, c, h)
                } else {
                    emit_loose_eq_call(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                };
                let res = bool_to_jsval(&mut b, eq);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ne { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Eq)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let eq = if cold_site {
                    emit_relational_cmp(&mut b, &roots, &mut exc_block, ctx_val, a, c, h)
                } else {
                    emit_loose_eq_call(&mut b, &roots, ctx_val, a, c, h, &mut exc_block)
                };
                let t_val = b.ins().iconst(types::I64, JsValue::TRUE.raw_bits() as i64);
                let f_val = b.ins().iconst(types::I64, JsValue::FALSE.raw_bits() as i64);
                let res = b.ins().select(eq, f_val, t_val);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Lt { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_site {
                    let h = refs.helper(b.func, Helper::Lt)?;
                    emit_relational_cmp(&mut b, &roots, &mut exc_block, ctx_val, a, c, h)
                } else if uses_floats {
                    emit_float_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::LessThan,
                        &mut refs,
                        Helper::Lt,
                    )?
                } else {
                    emit_int_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedLessThan,
                        &mut refs,
                        Helper::Lt,
                    )?
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Le { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_site {
                    let h = refs.helper(b.func, Helper::Le)?;
                    emit_relational_cmp(&mut b, &roots, &mut exc_block, ctx_val, a, c, h)
                } else if uses_floats {
                    emit_float_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::LessThanOrEqual,
                        &mut refs,
                        Helper::Le,
                    )?
                } else {
                    emit_int_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedLessThanOrEqual,
                        &mut refs,
                        Helper::Le,
                    )?
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Gt { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_site {
                    let h = refs.helper(b.func, Helper::Gt)?;
                    emit_relational_cmp(&mut b, &roots, &mut exc_block, ctx_val, a, c, h)
                } else if uses_floats {
                    emit_float_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::GreaterThan,
                        &mut refs,
                        Helper::Gt,
                    )?
                } else {
                    emit_int_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedGreaterThan,
                        &mut refs,
                        Helper::Gt,
                    )?
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ge { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_site {
                    let h = refs.helper(b.func, Helper::Ge)?;
                    emit_relational_cmp(&mut b, &roots, &mut exc_block, ctx_val, a, c, h)
                } else if uses_floats {
                    emit_float_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::GreaterThanOrEqual,
                        &mut refs,
                        Helper::Ge,
                    )?
                } else {
                    emit_int_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedGreaterThanOrEqual,
                        &mut refs,
                        Helper::Ge,
                    )?
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::In { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::In)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::InstanceOf)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Jump { target } => {
                let tgt = pc_blocks[target as usize].unwrap();
                if target as usize <= pc {
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                } else {
                    b.ins().jump(tgt, &[]);
                }
                terminated = true;
            }
            Instr::JumpIfFalse { cond, target } => {
                let h = refs.helper(b.func, Helper::ToBoolean)?;
                let v = b.use_var(vars[cond as usize]);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                if cold_site {
                    let truthy = emit_cold_to_bool(&mut b, ctx_val, v, h);
                    b.ins().brif(truthy, fall, &[], branch_tgt, &[]);
                } else {
                    emit_to_bool_br(&mut b, ctx_val, v, h, fall, branch_tgt);
                }
                if is_backedge {
                    b.switch_to_block(branch_tgt);
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                }
                if fall_is_pc_block {
                    terminated = true;
                } else {
                    b.switch_to_block(fall);
                }
            }
            Instr::JumpIfTrue { cond, target } => {
                let h = refs.helper(b.func, Helper::ToBoolean)?;
                let v = b.use_var(vars[cond as usize]);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                if cold_site {
                    let truthy = emit_cold_to_bool(&mut b, ctx_val, v, h);
                    b.ins().brif(truthy, branch_tgt, &[], fall, &[]);
                } else {
                    emit_to_bool_br(&mut b, ctx_val, v, h, branch_tgt, fall);
                }
                if is_backedge {
                    b.switch_to_block(branch_tgt);
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                }
                if fall_is_pc_block {
                    terminated = true;
                } else {
                    b.switch_to_block(fall);
                }
            }
            Instr::JumpIfNullish { val, target } => {
                let v = b.use_var(vars[val as usize]);
                let masked = b.ins().band_imm_s(v, !1i64);
                let is_nullish =
                    b.ins()
                        .icmp_imm_s(IntCC::Equal, masked, JsValue::UNDEFINED.raw_bits() as i64);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                b.ins().brif(is_nullish, branch_tgt, &[], fall, &[]);
                if is_backedge {
                    b.switch_to_block(branch_tgt);
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                }
                if fall_is_pc_block {
                    terminated = true;
                } else {
                    b.switch_to_block(fall);
                }
            }
            Instr::JumpIfNotNullish { val, target } => {
                let v = b.use_var(vars[val as usize]);
                let masked = b.ins().band_imm_s(v, !1i64);
                let is_nullish =
                    b.ins()
                        .icmp_imm_s(IntCC::Equal, masked, JsValue::UNDEFINED.raw_bits() as i64);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                b.ins().brif(is_nullish, fall, &[], branch_tgt, &[]);
                if is_backedge {
                    b.switch_to_block(branch_tgt);
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                }
                if fall_is_pc_block {
                    terminated = true;
                } else {
                    b.switch_to_block(fall);
                }
            }
            Instr::LtJumpFalse { lhs, rhs, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                if cold_site {
                    let h = refs.helper(b.func, Helper::Lt)?;
                    let cond =
                        emit_relational_cmp(&mut b, &roots, &mut exc_block, ctx_val, a, c, h);
                    b.ins().brif(cond, fall, &[], branch_tgt, &[]);
                } else if uses_floats {
                    emit_float_cmp_br(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::LessThan,
                        &mut refs,
                        Helper::Lt,
                        fall,
                        branch_tgt,
                    )?;
                } else {
                    emit_int_cmp_br(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedLessThan,
                        &mut refs,
                        Helper::Lt,
                        fall,
                        branch_tgt,
                    )?;
                }
                if is_backedge {
                    b.switch_to_block(branch_tgt);
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                }
                if fall_is_pc_block {
                    terminated = true;
                } else {
                    b.switch_to_block(fall);
                }
            }
            Instr::LeJumpFalse { lhs, rhs, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                if cold_site {
                    let h = refs.helper(b.func, Helper::Le)?;
                    let cond =
                        emit_relational_cmp(&mut b, &roots, &mut exc_block, ctx_val, a, c, h);
                    b.ins().brif(cond, fall, &[], branch_tgt, &[]);
                } else if uses_floats {
                    emit_float_cmp_br(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::LessThanOrEqual,
                        &mut refs,
                        Helper::Le,
                        fall,
                        branch_tgt,
                    )?;
                } else {
                    emit_int_cmp_br(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedLessThanOrEqual,
                        &mut refs,
                        Helper::Le,
                        fall,
                        branch_tgt,
                    )?;
                }
                if is_backedge {
                    b.switch_to_block(branch_tgt);
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                }
                if fall_is_pc_block {
                    terminated = true;
                } else {
                    b.switch_to_block(fall);
                }
            }
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                if cold_site {
                    let h = refs.helper(b.func, Helper::Lt)?;
                    let boxed_imm = b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(imm as i32).raw_bits() as i64);
                    let cond = emit_relational_cmp(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        boxed_imm,
                        h,
                    );
                    b.ins().brif(cond, fall, &[], branch_tgt, &[]);
                } else if uses_floats {
                    emit_float_lt_imm_br(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        known.get(lhs),
                        imm as i32,
                        &mut refs,
                        fall,
                        branch_tgt,
                    )?;
                } else {
                    emit_int_lt_imm_br(
                        &mut b,
                        &roots,
                        &mut exc_block,
                        ctx_val,
                        a,
                        known.get(lhs),
                        imm as i32,
                        &mut refs,
                        fall,
                        branch_tgt,
                    )?;
                }
                if is_backedge {
                    b.switch_to_block(branch_tgt);
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, tgt)?;
                }
                if fall_is_pc_block {
                    terminated = true;
                } else {
                    b.switch_to_block(fall);
                }
            }
            Instr::NewObject { dst, cap } => {
                if !cold_site
                    && active_fused.is_none()
                    && (1..=4).contains(&cap)
                    && let Some(fused) = scan_fused_object_literal(
                        &proto.code,
                        pc,
                        dst,
                        pc_blocks,
                        compiled,
                        known,
                        scan_known,
                        undef_val,
                    )
                {
                    active_fused = Some(fused);
                } else {
                    let h = refs.helper(b.func, Helper::NewObject)?;
                    let cap_v = b.ins().iconst(types::I32, cap as i64);
                    let call = b.ins().call(h, &[ctx_val, cap_v]);
                    b.def_var(vars[dst as usize], b.inst_results(call)[0]);
                }
            }
            Instr::NewArray { dst, start, count } => {
                let h = refs.helper(b.func, Helper::NewArray)?;
                let ptr = store_args_to_slot(&mut b, args_slot, vars, start, count, ptr_ty);
                let cnt = b.ins().iconst(types::I32, count as i64);
                let call = b.ins().call(h, &[ctx_val, ptr, cnt]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::ArrayPush { arr, val } => {
                let h = refs.helper(b.func, Helper::ArrayPush)?;
                let a = b.use_var(vars[arr as usize]);
                let v = b.use_var(vars[val as usize]);
                b.ins().call(h, &[ctx_val, a, v]);
            }
            Instr::ArraySpread { arr, src } => {
                let h = refs.helper(b.func, Helper::ArraySpread)?;
                let a = b.use_var(vars[arr as usize]);
                let s = b.use_var(vars[src as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, a, s]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
            }
            Instr::ObjectSpread { obj, src } => {
                let h = refs.helper(b.func, Helper::ObjectSpread)?;
                let o = b.use_var(vars[obj as usize]);
                let s = b.use_var(vars[src as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, o, s]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
            }
            Instr::GetProp { dst, obj, key, ic } => {
                let h = refs.helper(b.func, Helper::GetProp)?;
                let o = b.use_var(vars[obj as usize]);
                let obj_k = known.get(obj);
                let res = if !cold_site
                    && has_loop
                    && !obj_k.is_non_object_prim()
                    && compiled.strings.get(key as usize).map(String::as_str) == Some("length")
                {
                    emit_get_length_inline(
                        &mut b,
                        &roots,
                        ctx_val,
                        o,
                        obj_k,
                        key,
                        proto_id,
                        ic,
                        fast_arrays_offset,
                        ptr_ty,
                        h,
                        &mut exc_block,
                    )
                } else if cold_site || obj_k.is_non_object_tag() {
                    let k = b.ins().iconst(types::I32, key as i64);
                    let p = b.ins().iconst(types::I32, proto_id as i64);
                    let ic_v = b.ins().iconst(types::I32, ic as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k, p, ic_v]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, &mut exc_block);
                    r
                } else {
                    emit_get_prop_ic_inline(
                        &mut b,
                        &roots,
                        ctx_val,
                        o,
                        key,
                        proto_id,
                        ic,
                        fn_ics_ptr.unwrap(),
                        fast_objects_offset,
                        ptr_ty,
                        little_endian,
                        h,
                        &mut exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetProp { obj, key, val, ic } => {
                let h = refs.helper(b.func, Helper::SetProp)?;
                let o = b.use_var(vars[obj as usize]);
                let v = b.use_var(vars[val as usize]);
                if cold_site || known.get(obj).is_non_object_tag() {
                    let k = b.ins().iconst(types::I32, key as i64);
                    let p = b.ins().iconst(types::I32, proto_id as i64);
                    let ic_v = b.ins().iconst(types::I32, ic as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k, v, p, ic_v]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, &mut exc_block);
                } else {
                    emit_set_prop_ic_inline(
                        &mut b,
                        &roots,
                        ctx_val,
                        o,
                        key,
                        v,
                        proto_id,
                        ic,
                        fn_ics_ptr.unwrap(),
                        fast_objects_offset,
                        ptr_ty,
                        little_endian,
                        h,
                        &mut exc_block,
                    );
                }
            }
            Instr::GetElem { dst, obj, key } => {
                let h = refs.helper(b.func, Helper::GetElem)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let res = if cold_site {
                    emit_cold_binop(&mut b, &roots, ctx_val, o, k, h, &mut exc_block)
                } else {
                    emit_get_elem_inline(
                        &mut b,
                        &roots,
                        ctx_val,
                        o,
                        k,
                        known.get(obj),
                        known.get(key),
                        fast_arrays_offset,
                        ptr_ty,
                        h,
                        &mut exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetElem { obj, key, val } => {
                let h = refs.helper(b.func, Helper::SetElem)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let v = b.use_var(vars[val as usize]);
                if cold_site {
                    let strict = b.ins().iconst(types::I32, i64::from(proto.strict));
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k, v, strict]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, &mut exc_block);
                } else {
                    emit_set_elem_inline(
                        &mut b,
                        &roots,
                        ctx_val,
                        o,
                        k,
                        v,
                        proto.strict,
                        known.get(obj),
                        known.get(key),
                        fast_arrays_offset,
                        ptr_ty,
                        h,
                        &mut exc_block,
                    );
                }
            }
            Instr::DefineOwnProp { obj, key, val } => {
                if let Some(fused) = active_fused.as_mut()
                    && fused.def_pcs[fused.next_idx as usize] == pc
                {
                    debug_assert_eq!(fused.obj_reg, obj);
                    debug_assert_eq!(fused.keys[fused.next_idx as usize], key);
                    let idx = fused.next_idx as usize;
                    fused.vals[idx] = b.use_var(vars[val as usize]);
                    fused.next_idx += 1;
                    if fused.next_idx == fused.count {
                        let fused = active_fused.take().unwrap();
                        let res = emit_fused_new_object(&mut b, &mut refs, ctx_val, &fused)?;
                        b.def_var(vars[fused.obj_reg as usize], res);
                    }
                } else {
                    let h = refs.helper(b.func, Helper::DefineOwnProp)?;
                    let o = b.use_var(vars[obj as usize]);
                    let k = b.ins().iconst(types::I32, i64::from(key));
                    let v = b.use_var(vars[val as usize]);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k, v]);
                    let res = b.inst_results(call)[0];
                    emit_exc_check(&mut b, res, &mut exc_block);
                }
            }
            Instr::DefineDataProp { obj, key, val } => {
                let h = refs.helper(b.func, Helper::DefineDataProp)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let v = b.use_var(vars[val as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, o, k, v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
            }
            Instr::DeleteElem { dst, obj, key } => {
                let h = refs.helper(b.func, Helper::DeleteElem)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let strict = b.ins().iconst(types::I32, i64::from(proto.strict));
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, o, k, strict]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::ObjectKeys { dst, obj } => {
                let h = refs.helper(b.func, Helper::ObjectKeys)?;
                let o = b.use_var(vars[obj as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, o]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::ForInHas {
                state,
                obj,
                key,
                idx,
            } => {
                let h = refs.helper(b.func, Helper::ForInHas)?;
                let s = b.use_var(vars[state as usize]);
                let o = b.use_var(vars[obj as usize]);
                let i = b.use_var(vars[idx as usize]);
                let next = emit_for_in_has_inline(
                    &mut b,
                    &roots,
                    ctx_val,
                    ptr_ty,
                    [s, o, i],
                    h,
                    &mut exc_block,
                    |b| b.use_var(vars[key as usize]),
                );
                b.def_var(vars[state as usize], next);
            }
            Instr::SetProto { obj, proto: p_reg } => {
                let h = refs.helper(b.func, Helper::SetProto)?;
                let o = b.use_var(vars[obj as usize]);
                let p = b.use_var(vars[p_reg as usize]);
                b.ins().call(h, &[ctx_val, o, p]);
            }
            Instr::DefineAccessor {
                obj,
                key,
                func,
                is_setter,
            } => {
                let h = refs.helper(b.func, Helper::DefineAccessor)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let f = b.use_var(vars[func as usize]);
                let s = b.ins().iconst(types::I32, i64::from(is_setter));
                b.ins().call(h, &[ctx_val, o, k, f, s]);
            }
            Instr::ToPropKey { dst, src } => {
                let h = refs.helper(b.func, Helper::ToPropKey)?;
                let a = b.use_var(vars[src as usize]);
                if cold_site {
                    roots.spill(&mut b);
                } else {
                    roots.spill_if_object(&mut b, &[a]);
                }
                let call = b.ins().call(h, &[ctx_val, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::ToElemKey { obj, key } => {
                if !known.get(key).is_non_object_prim() {
                    let k = b.use_var(vars[key as usize]);
                    let rel = b.ins().iadd_imm_s(k, (OBJECT_TAG as i64).wrapping_neg());
                    let is_object = b.ins().icmp_imm_s(
                        IntCC::UnsignedLessThan,
                        rel,
                        (SYMBOL_TAG - OBJECT_TAG) as i64,
                    );
                    let convert_blk = b.create_block();
                    b.set_cold_block(convert_blk);
                    let done_blk = b.create_block();
                    b.ins().brif(is_object, convert_blk, &[], done_blk, &[]);
                    b.switch_to_block(convert_blk);
                    let h = refs.helper(b.func, Helper::ToElemKey)?;
                    let o = b.use_var(vars[obj as usize]);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k]);
                    let res = b.inst_results(call)[0];
                    emit_exc_check(&mut b, res, &mut exc_block);
                    b.def_var(vars[key as usize], res);
                    b.ins().jump(done_blk, &[]);
                    b.switch_to_block(done_blk);
                }
            }
            Instr::SetFunctionName { func, key, prefix } => {
                let h = refs.helper(b.func, Helper::SetFunctionName)?;
                let f = b.use_var(vars[func as usize]);
                let k = b.use_var(vars[key as usize]);
                let p = b.ins().iconst(types::I32, i64::from(prefix));
                b.ins().call(h, &[ctx_val, f, k, p]);
            }
            Instr::MakeClosure {
                dst,
                proto_id: child_id,
            } => {
                let h = refs.helper(b.func, Helper::MakeClosure)?;
                let cid = b.ins().iconst(types::I32, child_id as i64);
                let call = b.ins().call(h, &[ctx_val, cid, this_val]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::CallKnown {
                dst,
                proto_id: target_proto,
                args_start,
                argc,
            } => {
                if poll_calls {
                    let ready = b.create_block();
                    emit_gc_poll_jump(&mut b, ctx_val, ptr_ty, &roots, &mut refs, ready)?;
                    b.switch_to_block(ready);
                }
                // The global binding of the function name can change at run time, so the
                // direct paths below run only while it still holds the function.
                let bound_blk = b.create_block();
                let unbound_blk = b.create_block();
                let done_blk = b.create_block();
                b.append_block_param(done_blk, types::I64);
                b.set_cold_block(unbound_blk);
                let known_bound = refs.helper(b.func, Helper::KnownBound)?;
                if cold_site {
                    let pid = b.ins().iconst(types::I32, i64::from(target_proto));
                    let call = b.ins().call(known_bound, &[ctx_val, pid]);
                    let bound = b.inst_results(call)[0];
                    b.ins().brif(bound, bound_blk, &[], unbound_blk, &[]);
                } else {
                    emit_known_bound_guard(
                        &mut b,
                        known_bound,
                        ctx_val,
                        ptr_ty,
                        target_proto,
                        bound_blk,
                        unbound_blk,
                    );
                }
                b.switch_to_block(unbound_blk);
                {
                    let h = refs.helper(b.func, Helper::CallKnownByName)?;
                    let ptr = store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                    let pid = b.ins().iconst(types::I32, target_proto as i64);
                    let cnt = b.ins().iconst(types::I32, argc as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, pid, ptr, cnt]);
                    let res = b.inst_results(call)[0];
                    emit_exc_check_or_jump(&mut b, res, &mut exc_block, done_blk, &[res.into()]);
                }
                b.switch_to_block(bound_blk);
                let target_proto_fn = &compiled.functions[target_proto as usize];
                let target_arity = target_proto_fn.arity;
                if target_proto_fn.upvalues.is_empty()
                    && argc <= target_arity
                    && let Some(callee_ref) = refs.direct(b.func, target_proto as usize)
                {
                    let mut call_args = [ctx_val; 2 + MAX_DIRECT_ARITY as usize];
                    call_args[0] = ctx_val;
                    call_args[1] = b
                        .ins()
                        .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64);
                    for i in 0..target_arity {
                        call_args[2 + i as usize] = if i < argc {
                            b.use_var(vars[(args_start + i) as usize])
                        } else {
                            b.ins()
                                .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64)
                        };
                    }
                    roots.spill(&mut b);
                    let call = b
                        .ins()
                        .call(callee_ref, &call_args[..2 + target_arity as usize]);
                    let res = b.inst_results(call)[0];
                    emit_exc_check_or_jump(&mut b, res, &mut exc_block, done_blk, &[res.into()]);
                } else if target_proto_fn.upvalues.is_empty()
                    && argc == target_arity
                    && let Some(twin) = direct_twins[target_proto as usize]
                {
                    let mut arg_known = [KnownVal::Any; MAX_DIRECT_ARITY as usize];
                    for (i, slot) in arg_known.iter_mut().enumerate().take(argc as usize) {
                        *slot = local_arg_known_val(
                            proto,
                            &compiled.constants,
                            pc_blocks,
                            pc,
                            args_start + i as u16,
                            known,
                        );
                    }
                    emit_inline_direct_twin_call(
                        &mut b,
                        &mut refs,
                        &roots,
                        args_slot,
                        vars,
                        ctx_val,
                        target_proto,
                        twin,
                        args_start,
                        argc,
                        &arg_known[..argc as usize],
                        &mut exc_block,
                        done_blk,
                        ptr_ty,
                    )?;
                } else {
                    let h = refs.helper(b.func, Helper::CallKnown)?;
                    let ptr = store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                    let pid = b.ins().iconst(types::I32, target_proto as i64);
                    let cnt = b.ins().iconst(types::I32, argc as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, pid, ptr, cnt]);
                    let res = b.inst_results(call)[0];
                    emit_exc_check_or_jump(&mut b, res, &mut exc_block, done_blk, &[res.into()]);
                }
                b.switch_to_block(done_blk);
                let res = b.block_params(done_blk)[0];
                b.def_var(vars[dst as usize], res);
            }
            Instr::Call {
                dst,
                callee,
                args_start,
                argc,
            } => {
                let c = b.use_var(vars[callee as usize]);
                let call = if argc == 0 {
                    let h = refs.helper(b.func, Helper::Call0)?;
                    roots.spill(&mut b);
                    b.ins().call(h, &[ctx_val, c])
                } else {
                    let h = refs.helper(b.func, Helper::Call)?;
                    let ptr = store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                    let cnt = b.ins().iconst(types::I32, argc as i64);
                    roots.spill(&mut b);
                    b.ins().call(h, &[ctx_val, c, ptr, cnt])
                };
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::DirectEval {
                dst,
                callee,
                args_start,
                argc,
                ctx: eval_ctx,
            } => {
                let h = refs.helper(b.func, Helper::DirectEval)?;
                let c = b.use_var(vars[callee as usize]);
                let ptr = store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                let cnt = b.ins().iconst(types::I32, argc as i64);
                let eval_ctx = b.ins().iconst(types::I32, i64::from(eval_ctx));
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, c, ptr, cnt, eval_ctx, this_val]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::CallMethod {
                dst,
                obj,
                key,
                args_start,
                argc,
                ic,
            } => {
                if argc == 1 {
                    let o = b.use_var(vars[obj as usize]);
                    let a0 = b.use_var(vars[args_start as usize]);
                    let call_method_1 = refs.helper(b.func, Helper::CallMethod1)?;
                    let res = if !cold_site
                        && compiled.strings.get(key as usize).map(String::as_str) == Some("push")
                    {
                        let push_fn = refs.helper(b.func, Helper::ArrayPushOne)?;
                        emit_array_push_one_inline(
                            &mut b,
                            &roots,
                            ctx_val,
                            o,
                            a0,
                            known.get(obj),
                            key,
                            proto_id,
                            ic,
                            push_fn,
                            call_method_1,
                            &mut exc_block,
                        )
                    } else {
                        let k = b.ins().iconst(types::I32, key as i64);
                        let packed_ic = b
                            .ins()
                            .iconst(types::I64, (((proto_id as u64) << 32) | (ic as u64)) as i64);
                        roots.spill(&mut b);
                        let call = b.ins().call(call_method_1, &[ctx_val, o, k, a0, packed_ic]);
                        let res = b.inst_results(call)[0];
                        emit_exc_check(&mut b, res, &mut exc_block);
                        res
                    };
                    b.def_var(vars[dst as usize], res);
                } else {
                    let h = refs.helper(b.func, Helper::CallMethod)?;
                    let o = b.use_var(vars[obj as usize]);
                    let k = b.ins().iconst(types::I32, key as i64);
                    let ptr = store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                    let cnt = b.ins().iconst(types::I32, argc as i64);
                    let p = b.ins().iconst(types::I32, proto_id as i64);
                    let ic_v = b.ins().iconst(types::I32, ic as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k, ptr, cnt, p, ic_v]);
                    let res = b.inst_results(call)[0];
                    emit_exc_check(&mut b, res, &mut exc_block);
                    b.def_var(vars[dst as usize], res);
                }
            }
            Instr::CallSpread {
                dst,
                callee,
                this_reg,
                args_arr,
            } => {
                let h = refs.helper(b.func, Helper::CallSpread)?;
                let c = b.use_var(vars[callee as usize]);
                let t = b.use_var(vars[this_reg as usize]);
                let a = b.use_var(vars[args_arr as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, c, t, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::ConstructSpread {
                dst,
                callee,
                args_arr,
            } => {
                let h = refs.helper(b.func, Helper::ConstructSpread)?;
                let c = b.use_var(vars[callee as usize]);
                let a = b.use_var(vars[args_arr as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, c, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Construct {
                dst,
                callee,
                args_start,
                argc,
            } => {
                let c = b.use_var(vars[callee as usize]);
                let res = match argc {
                    1 => {
                        let a0 = b.use_var(vars[args_start as usize]);
                        let h = refs.helper(b.func, Helper::Construct1)?;
                        roots.spill(&mut b);
                        let call = b.ins().call(h, &[ctx_val, c, a0]);
                        b.inst_results(call)[0]
                    }
                    2 => {
                        let a0 = b.use_var(vars[args_start as usize]);
                        let a1 = b.use_var(vars[args_start as usize + 1]);
                        let h = refs.helper(b.func, Helper::Construct2)?;
                        roots.spill(&mut b);
                        let call = b.ins().call(h, &[ctx_val, c, a0, a1]);
                        b.inst_results(call)[0]
                    }
                    _ => {
                        let h = refs.helper(b.func, Helper::Construct)?;
                        let ptr =
                            store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                        let cnt = b.ins().iconst(types::I32, argc as i64);
                        roots.spill(&mut b);
                        let call = b.ins().call(h, &[ctx_val, c, ptr, cnt]);
                        b.inst_results(call)[0]
                    }
                };
                emit_exc_check(&mut b, res, &mut exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Return { val } => {
                let v = b.use_var(vars[val as usize]);
                roots.unlink(&mut b, ctx_val);
                b.ins().return_(&[v]);
                terminated = true;
            }
            Instr::Throw { val } => {
                let h = refs.helper(b.func, Helper::Throw)?;
                let v = b.use_var(vars[val as usize]);
                let call = b.ins().call(h, &[ctx_val, v]);
                let res = b.inst_results(call)[0];
                roots.unlink(&mut b, ctx_val);
                b.ins().return_(&[res]);
                terminated = true;
            }
            Instr::GetUpval { dst, idx } => {
                let base = *cached_upvalues_base.get_or_insert_with(|| {
                    b.ins().load(
                        ptr_ty,
                        MachMemFlags::trusted(),
                        ctx_val,
                        upvalues_ptr_offset,
                    )
                });
                let off = upval_offsets[idx as usize].expect("used upvalue offset loaded");
                let addr = b.ins().iadd(base, off);
                let val = b.ins().load(types::I64, MachMemFlags::trusted(), addr, 0);
                b.def_var(vars[dst as usize], val);

                // Fuse `GetUpval { dst, idx }` -> `AddIntImm`/`SubIntImm`/`Inc`/`Dec`
                // -> `SetUpval { idx, src }` in the same basic block so the `i32`
                // fast path stores straight back to `addr` without reloading
                // `ctx->upvalues_ptr` or recomputing `base + off`.
                if active_fused.is_none()
                    && !cold_site
                    && pc + 2 < code_len
                    && pc_blocks[pc + 1].is_none()
                    && pc_blocks[pc + 2].is_none()
                    && let Instr::SetUpval { idx: set_idx, src } = proto.code[pc + 2]
                    && set_idx == idx
                {
                    let fused_op = match proto.code[pc + 1] {
                        Instr::AddIntImm {
                            dst: arith_dst,
                            lhs,
                            imm,
                        } if !uses_floats && lhs == dst && arith_dst == src => {
                            Some((arith_dst, UpvalIntOp::AddImm(imm as i32)))
                        }
                        Instr::SubIntImm {
                            dst: arith_dst,
                            lhs,
                            imm,
                        } if !uses_floats && lhs == dst && arith_dst == src => {
                            Some((arith_dst, UpvalIntOp::SubImm(imm as i32)))
                        }
                        Instr::Inc { reg } if reg == dst && reg == src => {
                            Some((reg, UpvalIntOp::Inc))
                        }
                        Instr::Dec { reg } if reg == dst && reg == src => {
                            Some((reg, UpvalIntOp::Dec))
                        }
                        _ => None,
                    };
                    if let Some((arith_dst, op)) = fused_op {
                        let arith_instr = proto.code[pc + 1];
                        let set_instr = proto.code[pc + 2];
                        if !cold_fallback {
                            known.step(instr, &compiled.constants);
                        }
                        roots.begin(&mut b, pc + 1, arith_instr);
                        let res = emit_fused_upval_int_arith(
                            &mut b,
                            &roots,
                            ctx_val,
                            ptr_ty,
                            upvalues_ptr_offset,
                            addr,
                            off,
                            val,
                            op,
                            &mut refs,
                            &mut exc_block,
                        )?;
                        b.def_var(vars[arith_dst as usize], res);
                        if !cold_fallback {
                            known.step(arith_instr, &compiled.constants);
                            known.step(set_instr, &compiled.constants);
                        }
                        cached_upvalues_base = None;
                        if pc + 3 < code_len
                            && pc_blocks[pc + 3].is_none()
                            && let Instr::GetUpval {
                                dst: next_dst,
                                idx: next_idx,
                            } = proto.code[pc + 3]
                            && next_idx == idx
                        {
                            b.def_var(vars[next_dst as usize], res);
                            if !cold_fallback {
                                known.step(proto.code[pc + 3], &compiled.constants);
                            }
                            pc += 4;
                            continue;
                        }
                        pc += 3;
                        continue;
                    }
                }
            }
            Instr::SetUpval { idx, src } => {
                let base = *cached_upvalues_base.get_or_insert_with(|| {
                    b.ins().load(
                        ptr_ty,
                        MachMemFlags::trusted(),
                        ctx_val,
                        upvalues_ptr_offset,
                    )
                });
                let off = upval_offsets[idx as usize].expect("used upvalue offset loaded");
                let addr = b.ins().iadd(base, off);
                let val = b.use_var(vars[src as usize]);
                b.ins().store(MachMemFlags::trusted(), val, addr, 0);
                // Forward `SetUpval { idx, src }` directly into an immediately
                // following non-targeted `GetUpval { dst, idx }` in the same
                // basic block (e.g. `count += 1; return count;`).
                if pc + 1 < code_len
                    && pc_blocks[pc + 1].is_none()
                    && let Instr::GetUpval { dst, idx: next_idx } = proto.code[pc + 1]
                    && next_idx == idx
                {
                    b.def_var(vars[dst as usize], val);
                    if !cold_fallback {
                        known.step(instr, &compiled.constants);
                        known.step(proto.code[pc + 1], &compiled.constants);
                    }
                    pc += 2;
                    continue;
                }
            }
            Instr::GetLocalCell { .. }
            | Instr::SetLocalCell { .. }
            | Instr::GetGlobalOrUndef { .. }
            | Instr::DeleteGlobal { .. }
            | Instr::ReboxLocalCell { .. }
            | Instr::LoadEmpty { .. }
            | Instr::CheckTdz { .. }
            | Instr::LoadNewTarget { .. }
            | Instr::LoadArguments { .. }
            | Instr::FreezeObject { .. }
            | Instr::GetTemplateObject { .. }
            | Instr::SetHomeObject { .. }
            | Instr::SetSuperCtor { .. }
            | Instr::SetFieldInit { .. }
            | Instr::DefineMethod { .. }
            | Instr::SuperCall { .. }
            | Instr::SuperCallFrom { .. }
            | Instr::GetSuperProp { .. }
            | Instr::GetSuperElem { .. }
            | Instr::GetSuperBase { .. }
            | Instr::GetSuperRef { .. }
            | Instr::SetSuperRef { .. }
            | Instr::AllocPrivateBrand { .. }
            | Instr::DefinePrivate { .. }
            | Instr::GetPrivate { .. }
            | Instr::SetPrivate { .. }
            | Instr::HasPrivate { .. }
            | Instr::EnterWith { .. }
            | Instr::GetWithBinding { .. }
            | Instr::SetWithBinding { .. }
            | Instr::ResolveWith { .. }
            | Instr::Dispose { .. }
            | Instr::AddDisposable { .. }
            | Instr::MakeSuppressedError { .. }
            | Instr::ObjectRest { .. }
            | Instr::NewDecoratorContext { .. }
            | Instr::RunInitializers { .. }
            | Instr::CloseDecoratorContext { .. }
            | Instr::ThrowTypeError { .. }
            | Instr::ThrowReferenceError { .. }
            | Instr::CallWithThis { .. }
            | Instr::GetIterator { .. }
            | Instr::IterStep { .. }
            | Instr::IterClose { .. }
            | Instr::Yield { .. }
            | Instr::Await { .. }
            | Instr::NewRegExp { .. }
            | Instr::NewRegExpUtf16 { .. }
            | Instr::ImportModule { .. }
            | Instr::DynamicImport { .. }
            | Instr::DynamicImportSource { .. }
            | Instr::DynamicImportDefer { .. }
            | Instr::LoadImportMeta { .. }
            | Instr::ExportBinding { .. }
            | Instr::ReexportBinding { .. }
            | Instr::ExportStar { .. } => {
                unreachable!("VM-only instructions excluded by is_native_eligible")
            }
            Instr::Nop => {}
        }
        if !matches!(
            instr,
            Instr::GetUpval { .. }
                | Instr::SetUpval { .. }
                | Instr::LoadConst { .. }
                | Instr::LoadInt { .. }
                | Instr::LoadUndef { .. }
                | Instr::LoadNull { .. }
                | Instr::LoadTrue { .. }
                | Instr::LoadFalse { .. }
                | Instr::LoadThis { .. }
                | Instr::Move { .. }
                | Instr::Nop
        ) {
            cached_upvalues_base = None;
        }
        if !cold_fallback {
            known.step(instr, &compiled.constants);
        }
        pc += 1;
    }
    debug_assert!(active_fused.is_none());

    if !terminated {
        let u = b
            .ins()
            .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64);
        roots.unlink(&mut b, ctx_val);
        b.ins().return_(&[u]);
    }

    if let Some(exc_block) = exc_block {
        b.switch_to_block(exc_block);
        roots.unlink(&mut b, ctx_val);
        let exc_val = b.ins().iconst(types::I64, EXCEPTION_SENTINEL as i64);
        b.ins().return_(&[exc_val]);
    }

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
    Ok(())
}

/// Polls `alloc_since_gc >= gc_threshold` at a call or loop back-edge, spilling live
/// heap roots and calling `sje_rt_gc_safepoint` on a cold path before jumping
/// to `tgt`.
fn emit_gc_poll_jump(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    ptr_ty: types::Type,
    roots: &RootFrame<'_>,
    refs: &mut FuncRefs<'_>,
    tgt: Block,
) -> Result<(), String> {
    let ptr_bytes = ptr_ty.bytes() as i32;
    let alloc_ptr = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, 8 * ptr_bytes);
    let alloc = b.ins().load(ptr_ty, MachMemFlags::trusted(), alloc_ptr, 0);
    let thresh_ptr = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, 9 * ptr_bytes);
    let thresh = b.ins().load(ptr_ty, MachMemFlags::trusted(), thresh_ptr, 0);
    let should_gc = b
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, alloc, thresh);
    let gc_blk = b.create_block();
    b.set_cold_block(gc_blk);
    b.ins().brif(should_gc, gc_blk, &[], tgt, &[]);
    b.switch_to_block(gc_blk);
    roots.spill_for_gc_poll(b);
    let h = refs.helper(b.func, Helper::GcSafepoint)?;
    b.ins().call(h, &[ctx]);
    b.ins().jump(tgt, &[]);
    Ok(())
}

/// Inline shape-guarded object property read (`GetProp`) directly in machine code.
#[allow(clippy::too_many_arguments)]
fn emit_get_prop_ic_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    obj: Value,
    key: u32,
    proto_id: u32,
    ic: u32,
    fn_ics_ptr: Value,
    fast_objects_offset: i32,
    ptr_ty: types::Type,
    little_endian: bool,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    let check_shape_blk = b.create_block();
    let hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let obj_idx64 = b.ins().bxor_imm_s(obj, OBJECT_TAG as i64);
    let obj_hi = b.ins().ushr_imm_s(obj_idx64, 32);
    let is_obj = b.ins().icmp_imm_s(IntCC::Equal, obj_hi, 0);
    b.ins().brif(is_obj, check_shape_blk, &[], slow_blk, &[]);

    b.switch_to_block(check_shape_blk);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_size = u64::from(ptr_ty.bytes()) + 8;
    let obj_idx = if ptr_ty == types::I64 {
        obj_idx64
    } else {
        b.ins().ireduce(ptr_ty, obj_idx64)
    };
    let obj_off = if view_size.is_power_of_two() {
        b.ins()
            .ishl_imm_s(obj_idx, i64::from(view_size.trailing_zeros()))
    } else {
        b.ins().imul_imm_s(obj_idx, view_size as i64)
    };
    let objs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_objects_offset);
    let view_ptr = b.ins().iadd(objs_base, obj_off);

    let (hit, ic_packed) = if little_endian {
        // `ShapeIc` lays out `shape_id: u32` (low) then `slot: u32` (high).
        // `FastObjectView` lays out `shape_id: u32` (low) then `flags: u32` (high) at `ptr_bytes`.
        let ic_val = b.ins().load(
            types::I64,
            MachMemFlags::new().with_notrap(),
            fn_ics_ptr,
            (ic as i32) * 8,
        );
        let shape_and_flags = b.ins().load(
            types::I64,
            MachMemFlags::new().with_notrap(),
            view_ptr,
            ptr_bytes,
        );
        let ic_shape = b.ins().ireduce(types::I32, ic_val);
        let expected = b.ins().uextend(types::I64, ic_shape);
        let hit = b.ins().icmp(IntCC::Equal, shape_and_flags, expected);
        (hit, Some(ic_val))
    } else {
        let ic_shape = b.ins().load(
            types::I32,
            MachMemFlags::trusted(),
            fn_ics_ptr,
            (ic as i32) * 8,
        );
        let obj_shape = b
            .ins()
            .load(types::I32, MachMemFlags::trusted(), view_ptr, ptr_bytes);
        let obj_flags = b
            .ins()
            .load(types::I32, MachMemFlags::trusted(), view_ptr, ptr_bytes + 4);
        let shape_eq = b.ins().icmp(IntCC::Equal, obj_shape, ic_shape);
        let not_dict = b.ins().icmp_imm_s(IntCC::Equal, obj_flags, 0);
        (b.ins().band(shape_eq, not_dict), None)
    };
    b.ins().brif(hit, hit_blk, &[], slow_blk, &[]);

    b.switch_to_block(hit_blk);
    let slots_ptr = b.ins().load(ptr_ty, MachMemFlags::trusted(), view_ptr, 0);
    let slot_ext = if let Some(ic_val) = ic_packed {
        let slot64 = b.ins().ushr_imm_s(ic_val, 32);
        if ptr_ty == types::I64 {
            slot64
        } else {
            b.ins().ireduce(ptr_ty, slot64)
        }
    } else {
        let ic_slot = b.ins().load(
            types::I32,
            MachMemFlags::trusted(),
            fn_ics_ptr,
            (ic as i32) * 8 + 4,
        );
        b.ins().uextend(ptr_ty, ic_slot)
    };
    let slot_off = b.ins().ishl_imm_s(slot_ext, 3);
    let slot_addr = b.ins().iadd(slots_ptr, slot_off);
    let val = b
        .ins()
        .load(types::I64, MachMemFlags::trusted(), slot_addr, 0);
    b.ins().jump(merge_blk, &[val.into()]);

    b.switch_to_block(slow_blk);
    let k = b.ins().iconst(types::I32, key as i64);
    let p = b.ins().iconst(types::I32, proto_id as i64);
    let ic_v = b.ins().iconst(types::I32, ic as i64);
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, obj, k, p, ic_v]);
    let res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, res, exc_block, merge_blk, &[res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

/// Inline shape-guarded object property write (`SetProp`) directly in machine code.
#[allow(clippy::too_many_arguments)]
fn emit_set_prop_ic_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    obj: Value,
    key: u32,
    val: Value,
    proto_id: u32,
    ic: u32,
    fn_ics_ptr: Value,
    fast_objects_offset: i32,
    ptr_ty: types::Type,
    little_endian: bool,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) {
    let check_shape_blk = b.create_block();
    let hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();

    let obj_idx64 = b.ins().bxor_imm_s(obj, OBJECT_TAG as i64);
    let obj_hi = b.ins().ushr_imm_s(obj_idx64, 32);
    let is_obj = b.ins().icmp_imm_s(IntCC::Equal, obj_hi, 0);
    b.ins().brif(is_obj, check_shape_blk, &[], slow_blk, &[]);

    b.switch_to_block(check_shape_blk);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_size = u64::from(ptr_ty.bytes()) + 8;
    let obj_idx = if ptr_ty == types::I64 {
        obj_idx64
    } else {
        b.ins().ireduce(ptr_ty, obj_idx64)
    };
    let obj_off = if view_size.is_power_of_two() {
        b.ins()
            .ishl_imm_s(obj_idx, i64::from(view_size.trailing_zeros()))
    } else {
        b.ins().imul_imm_s(obj_idx, view_size as i64)
    };
    let objs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_objects_offset);
    let view_ptr = b.ins().iadd(objs_base, obj_off);

    let (hit, ic_packed) = if little_endian {
        let ic_val = b.ins().load(
            types::I64,
            MachMemFlags::new().with_notrap(),
            fn_ics_ptr,
            (ic as i32) * 8,
        );
        let shape_and_flags = b.ins().load(
            types::I64,
            MachMemFlags::new().with_notrap(),
            view_ptr,
            ptr_bytes,
        );
        let ic_shape = b.ins().ireduce(types::I32, ic_val);
        let expected = b.ins().uextend(types::I64, ic_shape);
        let hit = b.ins().icmp(IntCC::Equal, shape_and_flags, expected);
        (hit, Some(ic_val))
    } else {
        let ic_shape = b.ins().load(
            types::I32,
            MachMemFlags::trusted(),
            fn_ics_ptr,
            (ic as i32) * 8,
        );
        let obj_shape = b
            .ins()
            .load(types::I32, MachMemFlags::trusted(), view_ptr, ptr_bytes);
        let obj_flags = b
            .ins()
            .load(types::I32, MachMemFlags::trusted(), view_ptr, ptr_bytes + 4);
        let shape_eq = b.ins().icmp(IntCC::Equal, obj_shape, ic_shape);
        let mutable_shape = b.ins().icmp_imm_s(IntCC::Equal, obj_flags, 0);
        (b.ins().band(shape_eq, mutable_shape), None)
    };
    b.ins().brif(hit, hit_blk, &[], slow_blk, &[]);

    b.switch_to_block(hit_blk);
    let slots_ptr = b.ins().load(ptr_ty, MachMemFlags::trusted(), view_ptr, 0);
    let slot_ext = if let Some(ic_val) = ic_packed {
        let slot64 = b.ins().ushr_imm_s(ic_val, 32);
        if ptr_ty == types::I64 {
            slot64
        } else {
            b.ins().ireduce(ptr_ty, slot64)
        }
    } else {
        let ic_slot = b.ins().load(
            types::I32,
            MachMemFlags::trusted(),
            fn_ics_ptr,
            (ic as i32) * 8 + 4,
        );
        b.ins().uextend(ptr_ty, ic_slot)
    };
    let slot_off = b.ins().ishl_imm_s(slot_ext, 3);
    let slot_addr = b.ins().iadd(slots_ptr, slot_off);
    b.ins().store(MachMemFlags::trusted(), val, slot_addr, 0);
    b.ins().jump(merge_blk, &[]);

    b.switch_to_block(slow_blk);
    let k = b.ins().iconst(types::I32, key as i64);
    let p = b.ins().iconst(types::I32, proto_id as i64);
    let ic_v = b.ins().iconst(types::I32, ic as i64);
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, obj, k, val, p, ic_v]);
    let res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, res, exc_block, merge_blk, &[]);

    b.switch_to_block(merge_blk);
}

/// Inline `.length` read for dense arrays in looping functions, falling back
/// to `sje_rt_get_prop` for non-arrays, frozen arrays, or arrays with extra props.
#[allow(clippy::too_many_arguments)]
fn emit_get_length_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    obj: Value,
    obj_k: KnownVal,
    key: u32,
    proto_id: u32,
    ic: u32,
    fast_arrays_offset: i32,
    ptr_ty: types::Type,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let arr_idx64 = b.ins().bxor_imm_s(obj, ARRAY_TAG as i64);
    if !obj_k.is_array() {
        let arr_blk = b.create_block();
        let arr_hi = b.ins().ushr_imm_s(arr_idx64, 32);
        let is_arr = b.ins().icmp_imm_s(IntCC::Equal, arr_hi, 0);
        b.ins().brif(is_arr, arr_blk, &[], slow_blk, &[]);
        b.switch_to_block(arr_blk);
    }

    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_shift = core::mem::size_of::<FastArrayView>().trailing_zeros() as i64;
    let arr_idx = if ptr_ty == types::I64 {
        arr_idx64
    } else {
        b.ins().ireduce(ptr_ty, arr_idx64)
    };
    let arr_off = b.ins().ishl_imm_s(arr_idx, view_shift);
    let arrs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_arrays_offset);
    let view_ptr = b.ins().iadd(arrs_base, arr_off);
    let data_ptr = b.ins().load(ptr_ty, MachMemFlags::trusted(), view_ptr, 0);
    let len = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), view_ptr, ptr_bytes);
    let len64 = if ptr_ty == types::I64 {
        len
    } else {
        b.ins().uextend(types::I64, len)
    };
    let valid_ptr = b.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
    let fits_i32 = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, len64, i64::from(i32::MAX));
    let valid_view = b.ins().band(valid_ptr, fits_i32);
    let boxed_len = b.ins().bor_imm_s(len64, INT_TAG as i64);
    b.ins()
        .brif(valid_view, merge_blk, &[boxed_len.into()], slow_blk, &[]);

    b.switch_to_block(slow_blk);
    let k = b.ins().iconst(types::I32, key as i64);
    let p = b.ins().iconst(types::I32, proto_id as i64);
    let ic_v = b.ins().iconst(types::I32, ic as i64);
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, obj, k, p, ic_v]);
    let res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, res, exc_block, merge_blk, &[res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

/// Inline-guarded `arr.push(val)` fast path avoiding GC root spills and
/// `args_slot` traffic on dense mutable arrays.
#[allow(clippy::too_many_arguments)]
fn emit_array_push_one_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    obj: Value,
    val: Value,
    obj_k: KnownVal,
    key: u32,
    proto_id: u32,
    ic: u32,
    push_fn: FuncRef,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    if !obj_k.is_array() {
        let arr_blk = b.create_block();
        let arr_idx64 = b.ins().bxor_imm_s(obj, ARRAY_TAG as i64);
        let arr_hi = b.ins().ushr_imm_s(arr_idx64, 32);
        let is_arr = b.ins().icmp_imm_s(IntCC::Equal, arr_hi, 0);
        b.ins().brif(is_arr, arr_blk, &[], slow_blk, &[]);
        b.switch_to_block(arr_blk);
    }

    let fast_call = b.ins().call(push_fn, &[ctx, obj, val]);
    let fast_res = b.inst_results(fast_call)[0];
    let is_miss = b
        .ins()
        .icmp_imm_s(IntCC::Equal, fast_res, ARRAY_PUSH_MISS_SENTINEL as i64);
    b.ins()
        .brif(is_miss, slow_blk, &[], merge_blk, &[fast_res.into()]);

    b.switch_to_block(slow_blk);
    let k = b.ins().iconst(types::I32, key as i64);
    let packed_ic = b
        .ins()
        .iconst(types::I64, (((proto_id as u64) << 32) | (ic as u64)) as i64);
    roots.spill(b);
    let slow_call = b.ins().call(slow_fn, &[ctx, obj, k, val, packed_ic]);
    let slow_res = b.inst_results(slow_call)[0];
    emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

/// Inline dense array indexed load (`arr[i]`) directly in machine code.
#[allow(clippy::too_many_arguments)]
fn emit_get_elem_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    obj: Value,
    key: Value,
    obj_k: KnownVal,
    key_k: KnownVal,
    fast_arrays_offset: i32,
    ptr_ty: types::Type,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    let hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let _ = key_k;
    // `obj ^ ARRAY_TAG` has upper 32 bits == 0 iff `obj` is an `ArrId`, and
    // `key ^ INT_TAG` has upper 33 bits == 0 iff `key` is a non-negative `i32`.
    let arr_idx64 = b.ins().bxor_imm_s(obj, ARRAY_TAG as i64);
    let idx64 = b.ins().bxor_imm_s(key, INT_TAG as i64);
    let check_bounds_blk = b.create_block();
    let bad = if obj_k.is_array() {
        b.ins().ushr_imm_s(idx64, 31)
    } else {
        let bad_arr = b.ins().ushr_imm_s(arr_idx64, 32);
        let bad_key = b.ins().ushr_imm_s(idx64, 31);
        b.ins().bor(bad_arr, bad_key)
    };
    let fast_ok = b.ins().icmp_imm_s(IntCC::Equal, bad, 0);
    b.ins().brif(fast_ok, check_bounds_blk, &[], slow_blk, &[]);
    b.switch_to_block(check_bounds_blk);

    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_shift = core::mem::size_of::<FastArrayView>().trailing_zeros() as i64;
    let arr_idx = if ptr_ty == types::I64 {
        arr_idx64
    } else {
        b.ins().ireduce(ptr_ty, arr_idx64)
    };
    let arr_off = b.ins().ishl_imm_s(arr_idx, view_shift);
    let arrs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_arrays_offset);
    let view_ptr = b.ins().iadd(arrs_base, arr_off);
    let len = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), view_ptr, ptr_bytes);

    let idx = if ptr_ty == types::I64 {
        idx64
    } else {
        b.ins().ireduce(ptr_ty, idx64)
    };
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx, len);
    b.ins().brif(in_bounds, hit_blk, &[], slow_blk, &[]);

    b.switch_to_block(hit_blk);
    let data_ptr = b.ins().load(ptr_ty, MachMemFlags::trusted(), view_ptr, 0);
    let elem_off = b.ins().ishl_imm_s(idx, 3);
    let elem_addr = b.ins().iadd(data_ptr, elem_off);
    let val = b
        .ins()
        .load(types::I64, MachMemFlags::trusted(), elem_addr, 0);
    // A hole has no own property, so the helper reads it through the prototype chain.
    let is_hole = b
        .ins()
        .icmp_imm_s(IntCC::Equal, val, JsValue::EMPTY.raw_bits() as i64);
    b.ins()
        .brif(is_hole, slow_blk, &[], merge_blk, &[val.into()]);

    b.switch_to_block(slow_blk);
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, obj, key]);
    let res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, res, exc_block, merge_blk, &[res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

/// Inline dense array indexed store (`arr[i] = val`) directly in machine code.
#[allow(clippy::too_many_arguments)]
fn emit_set_elem_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    obj: Value,
    key: Value,
    val: Value,
    strict: bool,
    obj_k: KnownVal,
    key_k: KnownVal,
    fast_arrays_offset: i32,
    ptr_ty: types::Type,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) {
    let hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();

    let _ = key_k;
    let arr_idx64 = b.ins().bxor_imm_s(obj, ARRAY_TAG as i64);
    let idx64 = b.ins().bxor_imm_s(key, INT_TAG as i64);
    let check_bounds_blk = b.create_block();
    let bad = if obj_k.is_array() {
        b.ins().ushr_imm_s(idx64, 31)
    } else {
        let bad_arr = b.ins().ushr_imm_s(arr_idx64, 32);
        let bad_key = b.ins().ushr_imm_s(idx64, 31);
        b.ins().bor(bad_arr, bad_key)
    };
    let fast_ok = b.ins().icmp_imm_s(IntCC::Equal, bad, 0);
    b.ins().brif(fast_ok, check_bounds_blk, &[], slow_blk, &[]);
    b.switch_to_block(check_bounds_blk);

    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_shift = core::mem::size_of::<FastArrayView>().trailing_zeros() as i64;
    let arr_idx = if ptr_ty == types::I64 {
        arr_idx64
    } else {
        b.ins().ireduce(ptr_ty, arr_idx64)
    };
    let arr_off = b.ins().ishl_imm_s(arr_idx, view_shift);
    let arrs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_arrays_offset);
    let view_ptr = b.ins().iadd(arrs_base, arr_off);
    let len = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), view_ptr, ptr_bytes);

    let idx = if ptr_ty == types::I64 {
        idx64
    } else {
        b.ins().ireduce(ptr_ty, idx64)
    };
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx, len);
    b.ins().brif(in_bounds, hit_blk, &[], slow_blk, &[]);

    b.switch_to_block(hit_blk);
    let data_ptr = b.ins().load(ptr_ty, MachMemFlags::trusted(), view_ptr, 0);
    let elem_off = b.ins().ishl_imm_s(idx, 3);
    let elem_addr = b.ins().iadd(data_ptr, elem_off);
    b.ins().store(MachMemFlags::trusted(), val, elem_addr, 0);
    b.ins().jump(merge_blk, &[]);

    b.switch_to_block(slow_blk);
    let strict = b.ins().iconst(types::I32, i64::from(strict));
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, obj, key, val, strict]);
    let res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, res, exc_block, merge_blk, &[]);

    b.switch_to_block(merge_blk);
}

#[inline]
fn instr_falls_through(instr: Instr) -> bool {
    !matches!(
        instr,
        Instr::Jump { .. }
            | Instr::Return { .. }
            | Instr::Throw { .. }
            | Instr::ThrowTypeError { .. }
            | Instr::ThrowReferenceError { .. }
    )
}

#[inline]
pub(crate) fn instr_jump_target(instr: Instr) -> Option<u32> {
    match instr {
        Instr::Jump { target }
        | Instr::JumpIfFalse { target, .. }
        | Instr::JumpIfTrue { target, .. }
        | Instr::JumpIfNullish { target, .. }
        | Instr::JumpIfNotNullish { target, .. }
        | Instr::LtJumpFalse { target, .. }
        | Instr::LeJumpFalse { target, .. }
        | Instr::LtIntImmJumpFalse { target, .. } => Some(target),
        _ => None,
    }
}

/// Returns `true` if `code` contains any comparison or `Not` immediately
/// followed by a non-targeted `JumpIfFalse`/`JumpIfTrue` on its destination.
fn has_fusable_cond_branch(code: &[Instr], pc_blocks: &[Option<Block>]) -> bool {
    for pc in 0..code.len().saturating_sub(1) {
        if pc_blocks[pc + 1].is_some() {
            continue;
        }
        let cond_dst = match code[pc] {
            Instr::Lt { dst, .. }
            | Instr::Le { dst, .. }
            | Instr::Gt { dst, .. }
            | Instr::Ge { dst, .. }
            | Instr::StrictEq { dst, .. }
            | Instr::StrictNe { dst, .. }
            | Instr::Not { dst, .. } => dst,
            _ => continue,
        };
        if matches!(
            code[pc + 1],
            Instr::JumpIfFalse { cond, .. } | Instr::JumpIfTrue { cond, .. } if cond == cond_dst
        ) {
            return true;
        }
    }
    false
}

/// Returns the fallthrough block for `next_pc`, reusing `pc_blocks[next_pc]`
/// when it already exists to avoid emitting an empty forwarding block.
#[inline]
fn next_fall_block(
    b: &mut FunctionBuilder<'_>,
    pc_blocks: &[Option<Block>],
    next_pc: usize,
    code_len: usize,
) -> (Block, bool) {
    if next_pc < code_len
        && let Some(blk) = pc_blocks[next_pc]
    {
        (blk, true)
    } else {
        (b.create_block(), false)
    }
}

/// Lowers `ForInHas` with inline fast paths for the two integer states that
/// `sje_rt_for_in_has` stores: the unchanged `Heap::proto_set_version`, and
/// `FOR_IN_DENSE_ARRAY` with an element still at `idx`. Returns the next state.
///
/// The helper runs the traps of a `Proxy` that can own the key, so the slow path
/// spills GC roots and checks for an exception.
#[allow(clippy::too_many_arguments)]
fn emit_for_in_has_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    ptr_ty: types::Type,
    [state, obj, idx]: [Value; 3],
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
    key: impl FnOnce(&mut FunctionBuilder<'_>) -> Value,
) -> Value {
    let dense_blk = b.create_block();
    let arr_blk = b.create_block();
    let elem_blk = b.create_block();
    let slow_blk = b.create_block();
    let join_blk = b.create_block();
    b.append_block_param(join_blk, types::I64);
    b.set_cold_block(slow_blk);

    // At the first key (`idx` is `0`), `state` has no value yet, and the loop starts
    // with the state that the `ObjectKeys` helper left in `Heap::for_in_initial_state`.
    let init_ptr = b.ins().load(
        ptr_ty,
        MachMemFlags::trusted(),
        ctx,
        core::mem::offset_of!(AotContext, for_in_initial_state_ptr) as i32,
    );
    let init = b
        .ins()
        .load(types::I64, MachMemFlags::trusted(), init_ptr, 0);
    let is_first = b
        .ins()
        .icmp_imm_s(IntCC::Equal, idx, JsValue::from_i32(0).raw_bits() as i64);
    let state = b.ins().select(is_first, init, state);
    let ver_ptr = b.ins().load(
        ptr_ty,
        MachMemFlags::trusted(),
        ctx,
        core::mem::offset_of!(AotContext, proto_set_version_ptr) as i32,
    );
    let ver = b
        .ins()
        .load(types::I64, MachMemFlags::trusted(), ver_ptr, 0);
    let boxed = b.ins().bor_imm_s(ver, INT_TAG as i64);
    let same = b.ins().icmp(IntCC::Equal, state, boxed);
    let fits = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, ver, i64::from(i32::MAX));
    let current = b.ins().band(same, fits);
    b.ins()
        .brif(current, join_blk, &[state.into()], dense_blk, &[]);

    b.switch_to_block(dense_blk);
    let dense_bits = JsValue::from_i32(FOR_IN_DENSE_ARRAY).raw_bits() as i64;
    let is_dense = b.ins().icmp_imm_s(IntCC::Equal, state, dense_bits);
    let arr_idx64 = b.ins().bxor_imm_s(obj, ARRAY_TAG as i64);
    let arr_hi = b.ins().ushr_imm_s(arr_idx64, 32);
    let is_arr = b.ins().icmp_imm_s(IntCC::Equal, arr_hi, 0);
    let is_int = emit_is_i32(b, idx);
    let dense_arr = b.ins().band(is_dense, is_arr);
    let dense_arr = b.ins().band(dense_arr, is_int);
    b.ins().brif(dense_arr, arr_blk, &[], slow_blk, &[]);

    b.switch_to_block(arr_blk);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_shift = core::mem::size_of::<FastArrayView>().trailing_zeros() as i64;
    let arr_idx = if ptr_ty == types::I64 {
        arr_idx64
    } else {
        b.ins().ireduce(ptr_ty, arr_idx64)
    };
    let arr_off = b.ins().ishl_imm_s(arr_idx, view_shift);
    let arrs_base = b.ins().load(
        ptr_ty,
        MachMemFlags::trusted(),
        ctx,
        core::mem::offset_of!(AotContext, fast_arrays_ptr) as i32,
    );
    let view_ptr = b.ins().iadd(arrs_base, arr_off);
    let data_ptr = b.ins().load(ptr_ty, MachMemFlags::trusted(), view_ptr, 0);
    let len = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), view_ptr, ptr_bytes);
    // The low 32 bits of `idx` as an unsigned index: a negative index is out of bounds.
    let i32v = b.ins().ireduce(types::I32, idx);
    let index = b.ins().uextend(ptr_ty, i32v);
    let valid_ptr = b.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, index, len);
    let ok = b.ins().band(valid_ptr, in_bounds);
    b.ins().brif(ok, elem_blk, &[], slow_blk, &[]);

    b.switch_to_block(elem_blk);
    let off = b.ins().ishl_imm_s(index, 3);
    let addr = b.ins().iadd(data_ptr, off);
    let elem = b.ins().load(types::I64, MachMemFlags::trusted(), addr, 0);
    let present = b
        .ins()
        .icmp_imm_s(IntCC::NotEqual, elem, JsValue::EMPTY.raw_bits() as i64);
    b.ins()
        .brif(present, join_blk, &[state.into()], slow_blk, &[]);

    b.switch_to_block(slow_blk);
    let k = key(b);
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, state, obj, k, idx]);
    let res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, res, exc_block, join_blk, &[res.into()]);

    b.switch_to_block(join_blk);
    b.block_params(join_blk)[0]
}

#[inline]
fn emit_is_i32(b: &mut FunctionBuilder<'_>, val: Value) -> Value {
    let tag = b.ins().sshr_imm_s(val, i64::from(TAG_SHIFT));
    b.ins().icmp_imm_s(IntCC::Equal, tag, INT_TAG_SHIFTED)
}

#[inline]
fn emit_both_i32(b: &mut FunctionBuilder<'_>, a: Value, c: Value) -> Value {
    let ta = b.ins().sshr_imm_s(a, i64::from(TAG_SHIFT));
    let tc = b.ins().sshr_imm_s(c, i64::from(TAG_SHIFT));
    let da = b.ins().iadd_imm_s(ta, -INT_TAG_SHIFTED);
    let dc = b.ins().iadd_imm_s(tc, -INT_TAG_SHIFTED);
    let combined = b.ins().bor(da, dc);
    b.ins().icmp_imm_s(IntCC::Equal, combined, 0)
}

#[inline]
fn emit_is_number(b: &mut FunctionBuilder<'_>, val: Value) -> Value {
    b.ins()
        .icmp_imm_u(IntCC::UnsignedLessThan, val, SPECIAL_TAG as i64)
}

#[inline]
fn emit_both_numbers(b: &mut FunctionBuilder<'_>, a: Value, c: Value) -> Value {
    let a_ok = emit_is_number(b, a);
    let c_ok = emit_is_number(b, c);
    b.ins().band(a_ok, c_ok)
}

/// Converts a known-numeric NaN-boxed `JsValue` (`val < SPECIAL_TAG`) to `f64` branchlessly.
#[inline]
fn emit_number_to_f64(b: &mut FunctionBuilder<'_>, val: Value) -> Value {
    let is_i32 = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, val, INT_TAG as i64);
    let i = b.ins().ireduce(types::I32, val);
    let from_i = b.ins().fcvt_from_sint(types::F64, i);
    let from_f = b.ins().bitcast(types::F64, MachMemFlags::new(), val);
    b.ins().select(is_i32, from_i, from_f)
}

#[inline]
fn emit_box_i32(b: &mut FunctionBuilder<'_>, v: Value) -> Value {
    let ext = b.ins().uextend(types::I64, v);
    b.ins().bor_imm_s(ext, INT_TAG as i64)
}

/// Boxes an `f64` as a NaN-boxed `JsValue`, canonicalizing `NaN` so it cannot alias tagged values.
#[inline]
fn emit_box_f64(b: &mut FunctionBuilder<'_>, f: Value) -> Value {
    let bits = b.ins().bitcast(types::I64, MachMemFlags::new(), f);
    let is_nan = b.ins().fcmp(FloatCC::Unordered, f, f);
    let canon_nan = b.ins().iconst(types::I64, CANONICAL_NAN_BITS as i64);
    b.ins().select(is_nan, canon_nan, bits)
}

/// Boxes an `f64` matching [`JsValue::from_number`] exactly: canonicalizes `NaN`
/// and narrows exact `i32` values (excluding `-0.0`) into inline integers.
#[inline]
fn emit_box_number(b: &mut FunctionBuilder<'_>, f: Value) -> Value {
    let bits = b.ins().bitcast(types::I64, MachMemFlags::new(), f);
    let is_nan = b.ins().fcmp(FloatCC::Unordered, f, f);
    let canon_nan = b.ins().iconst(types::I64, CANONICAL_NAN_BITS as i64);
    let boxed_f64 = b.ins().select(is_nan, canon_nan, bits);

    let i = b.ins().fcvt_to_sint_sat(types::I32, f);
    let back = b.ins().fcvt_from_sint(types::F64, i);
    let is_exact_int = b.ins().fcmp(FloatCC::Equal, back, f);
    let not_neg_zero = b.ins().icmp_imm_s(IntCC::NotEqual, bits, i64::MIN);
    let use_i32 = b.ins().band(is_exact_int, not_neg_zero);
    let boxed_i32 = emit_box_i32(b, i);
    b.ins().select(use_i32, boxed_i32, boxed_f64)
}

#[inline]
fn bool_to_jsval(b: &mut FunctionBuilder<'_>, cond: Value) -> Value {
    let t = b.ins().iconst(types::I64, JsValue::TRUE.raw_bits() as i64);
    let f = b.ins().iconst(types::I64, JsValue::FALSE.raw_bits() as i64);
    b.ins().select(cond, t, f)
}

#[inline]
fn ensure_exc_block(b: &mut FunctionBuilder<'_>, exc_block: &mut Option<Block>) -> Block {
    *exc_block.get_or_insert_with(|| {
        let blk = b.create_block();
        b.set_cold_block(blk);
        blk
    })
}

#[inline]
fn emit_exc_check(b: &mut FunctionBuilder<'_>, val: Value, exc_block: &mut Option<Block>) {
    let exc_blk = ensure_exc_block(b, exc_block);
    let is_exc = b
        .ins()
        .icmp_imm_s(IntCC::Equal, val, EXCEPTION_SENTINEL as i64);
    let ok_block = b.create_block();
    b.ins().brif(is_exc, exc_blk, &[], ok_block, &[]);
    b.switch_to_block(ok_block);
}

#[inline]
fn emit_exc_check_or_jump(
    b: &mut FunctionBuilder<'_>,
    val: Value,
    exc_block: &mut Option<Block>,
    next_block: Block,
    next_args: &[BlockArg],
) {
    let exc_blk = ensure_exc_block(b, exc_block);
    let is_exc = b
        .ins()
        .icmp_imm_s(IntCC::Equal, val, EXCEPTION_SENTINEL as i64);
    b.ins().brif(is_exc, exc_blk, &[], next_block, next_args);
}

#[inline]
fn emit_cold_binop(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let res = b.inst_results(call)[0];
    emit_exc_check(b, res, exc_block);
    res
}

#[inline]
fn emit_cold_unop(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let res = b.inst_results(call)[0];
    emit_exc_check(b, res, exc_block);
    res
}

#[inline]
fn emit_relational_cmp(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    exc_block: &mut Option<Block>,
    ctx: Value,
    a: Value,
    c: Value,
    slow_fn: FuncRef,
) -> Value {
    let result = emit_cold_binop(b, roots, ctx, a, c, slow_fn, exc_block);
    b.ins().icmp_imm_s(IntCC::NotEqual, result, 0)
}

/// Calls the `==` helper `slow_fn`, which can run JavaScript for an object
/// operand, after rooting the registers of the current instruction when an
/// operand is an object. Branches to the exception block when the helper throws
/// and returns the comparison result.
#[inline]
fn emit_loose_eq_call(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    roots.spill_if_object(b, &[a, c]);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    emit_exc_check(b, rv, exc_block);
    b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0)
}

#[inline]
fn emit_cold_cmp(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    slow_fn: FuncRef,
) -> Value {
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0)
}

#[inline]
fn emit_cold_to_bool(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    val: Value,
    slow_fn: FuncRef,
) -> Value {
    let call = b.ins().call(slow_fn, &[ctx, val]);
    let rv = b.inst_results(call)[0];
    b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0)
}

#[derive(Clone, Copy)]
enum IntArithOp {
    Add,
    Sub,
    Mul,
}

#[derive(Clone, Copy)]
enum FloatArithOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[allow(clippy::too_many_arguments)]
fn emit_float_arith_binop(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    op: FloatArithOp,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
    exc_block: &mut Option<Block>,
) -> Result<Value, String> {
    if ak.is_number() && ck.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = emit_number_to_f64(b, c);
        let rf = match op {
            FloatArithOp::Add => b.ins().fadd(af, cf),
            FloatArithOp::Sub => b.ins().fsub(af, cf),
            FloatArithOp::Mul => b.ins().fmul(af, cf),
            FloatArithOp::Div => b.ins().fdiv(af, cf),
        };
        return Ok(emit_box_f64(b, rf));
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let both = if ak.is_number() {
        emit_is_number(b, c)
    } else if ck.is_number() {
        emit_is_number(b, a)
    } else {
        emit_both_numbers(b, a, c)
    };
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let af = emit_number_to_f64(b, a);
    let cf = emit_number_to_f64(b, c);
    let rf = match op {
        FloatArithOp::Add => b.ins().fadd(af, cf),
        FloatArithOp::Sub => b.ins().fsub(af, cf),
        FloatArithOp::Mul => b.ins().fmul(af, cf),
        FloatArithOp::Div => b.ins().fdiv(af, cf),
    };
    let boxed = emit_box_f64(b, rf);
    b.ins().jump(merge_blk, &[boxed.into()]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, slow_helper)?;
    if !(ak.is_non_object_prim() && ck.is_non_object_prim()) {
        roots.spill(b);
    }
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[allow(clippy::too_many_arguments)]
fn emit_float_arith_imm(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    ak: KnownVal,
    imm: i32,
    is_add: bool,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
    exc_block: &mut Option<Block>,
) -> Result<Value, String> {
    if ak.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = b.ins().f64const(f64::from(imm));
        let rf = if is_add {
            b.ins().fadd(af, cf)
        } else {
            b.ins().fsub(af, cf)
        };
        return Ok(emit_box_f64(b, rf));
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let is_num = emit_is_number(b, a);
    b.ins().brif(is_num, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let af = emit_number_to_f64(b, a);
    let cf = b.ins().f64const(f64::from(imm));
    let rf = if is_add {
        b.ins().fadd(af, cf)
    } else {
        b.ins().fsub(af, cf)
    };
    let boxed = emit_box_f64(b, rf);
    b.ins().jump(merge_blk, &[boxed.into()]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, slow_helper)?;
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    if !ak.is_non_object_prim() {
        roots.spill(b);
    }
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

fn emit_float_neg(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let is_num = emit_is_number(b, a);
    b.ins().brif(is_num, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let af = emit_number_to_f64(b, a);
    let rf = b.ins().fneg(af);
    let boxed = emit_box_f64(b, rf);
    b.ins().jump(merge_blk, &[boxed.into()]);

    b.switch_to_block(slow_blk);
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

/// Computes Hacker's Delight Chapter 10 signed 32-bit division magic multiplier
/// `(mul_by, shift_by)` for non-power-of-two `d` (`d != 0, 1, -1`).
fn magic_s32(d: i32) -> (i32, u32) {
    debug_assert!(d != 0 && d != 1 && d != -1);
    let two31: u32 = 0x8000_0000;
    let mut p: u32 = 31;
    let ad: u32 = d.unsigned_abs();
    let t: u32 = two31 + ((d as u32) >> 31);
    let anc: u32 = (t - 1).wrapping_sub(t % ad);
    let mut q1: u32 = two31 / anc;
    let mut r1: u32 = two31 - q1 * anc;
    let mut q2: u32 = two31 / ad;
    let mut r2: u32 = two31 - q2 * ad;
    loop {
        p += 1;
        q1 *= 2;
        r1 *= 2;
        if r1 >= anc {
            q1 += 1;
            r1 -= anc;
        }
        q2 *= 2;
        r2 *= 2;
        if r2 >= ad {
            q2 += 1;
            r2 -= ad;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mul_by = if d < 0 {
        (q2 + 1).wrapping_neg() as i32
    } else {
        (q2 + 1) as i32
    };
    (mul_by, p - 32)
}

/// Strength-reduces signed 32-bit remainder `x % d` for a known safe constant
/// `d` (`d != 0 && d != -1`) so `NoOptIon` emits division-free code.
fn emit_srem_const_i32(b: &mut FunctionBuilder<'_>, x: Value, d: i32) -> Value {
    debug_assert!(d != 0 && d != -1);
    if d == 1 {
        return b.ins().iconst(types::I32, 0);
    }
    if d.unsigned_abs().is_power_of_two() {
        let k = d.trailing_zeros();
        let t1 = if k > 1 {
            b.ins().sshr_imm_s(x, i64::from(k - 1))
        } else {
            x
        };
        let t2 = b.ins().ushr_imm_s(t1, i64::from(32 - k));
        let t3 = b.ins().iadd(x, t2);
        let mask = (-1i32).wrapping_shl(k);
        let t4 = b.ins().band_imm_s(t3, i64::from(mask));
        return b.ins().isub(x, t4);
    }
    let (mul_by, shift_by) = magic_s32(d);
    let m = b.ins().iconst(types::I32, i64::from(mul_by));
    let mut q = b.ins().smulhi(x, m);
    if d > 0 && mul_by < 0 {
        q = b.ins().iadd(q, x);
    } else if d < 0 && mul_by > 0 {
        q = b.ins().isub(q, x);
    }
    if shift_by > 0 {
        q = b.ins().sshr_imm_s(q, i64::from(shift_by));
    }
    let sign_fix = b.ins().ushr_imm_s(q, 31);
    let quot = b.ins().iadd(q, sign_fix);
    let prod = b.ins().imul_imm_s(quot, i64::from(d));
    b.ins().isub(x, prod)
}

#[allow(clippy::too_many_arguments)]
fn emit_int_rem(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    refs: &mut FuncRefs<'_>,
    exc_block: &mut Option<Block>,
) -> Result<Value, String> {
    let safe_const_divisor = ck.const_i32().filter(|&v| v != 0 && v != -1);

    if let Some(divisor) = safe_const_divisor
        && ak.is_i32()
    {
        let ai = b.ins().ireduce(types::I32, a);
        let rem = emit_srem_const_i32(b, ai, divisor);
        let rem_zero = b.ins().icmp_imm_s(IntCC::Equal, rem, 0);
        let a_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ai, 0);
        let neg_zero = b.ins().band(rem_zero, a_neg);
        let boxed = emit_box_i32(b, rem);
        let neg_zero_bits = b
            .ins()
            .iconst(types::I64, JsValue::from_f64(-0.0).raw_bits() as i64);
        return Ok(b.ins().select(neg_zero, neg_zero_bits, boxed));
    }

    let div_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    if safe_const_divisor.is_some() {
        let a_int = emit_is_i32(b, a);
        b.ins().brif(a_int, div_blk, &[], slow_blk, &[]);
    } else {
        let check_blk = b.create_block();
        let both = if ak.is_i32() && ck.is_i32() {
            b.ins().jump(check_blk, &[]);
            None
        } else if ak.is_i32() {
            Some(emit_is_i32(b, c))
        } else if ck.is_i32() {
            Some(emit_is_i32(b, a))
        } else {
            Some(emit_both_i32(b, a, c))
        };
        if let Some(both) = both {
            b.ins().brif(both, check_blk, &[], slow_blk, &[]);
        }

        b.switch_to_block(check_blk);
        let ai = b.ins().ireduce(types::I32, a);
        let ci = b.ins().ireduce(types::I32, c);
        let is_zero = b.ins().icmp_imm_s(IntCC::Equal, ci, 0);
        let is_min = b.ins().icmp_imm_s(IntCC::Equal, ai, i32::MIN as i64);
        let is_neg1 = b.ins().icmp_imm_s(IntCC::Equal, ci, -1);
        let min_neg1 = b.ins().band(is_min, is_neg1);
        let unsafe_div = b.ins().bor(is_zero, min_neg1);
        b.ins().brif(unsafe_div, slow_blk, &[], div_blk, &[]);
    }

    b.switch_to_block(div_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let rem = if let Some(divisor) = safe_const_divisor {
        emit_srem_const_i32(b, ai, divisor)
    } else {
        let ci = b.ins().ireduce(types::I32, c);
        b.ins().srem(ai, ci)
    };
    let rem_zero = b.ins().icmp_imm_s(IntCC::Equal, rem, 0);
    let a_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ai, 0);
    let neg_zero = b.ins().band(rem_zero, a_neg);
    let boxed = emit_box_i32(b, rem);
    let neg_zero_bits = b
        .ins()
        .iconst(types::I64, JsValue::from_f64(-0.0).raw_bits() as i64);
    let res = b.ins().select(neg_zero, neg_zero_bits, boxed);
    b.ins().jump(merge_blk, &[res.into()]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, Helper::Rem)?;
    if !(ak.is_non_object_prim() && ck.is_non_object_prim()) {
        roots.spill(b);
    }
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    if ak.is_number() && ck.is_number() {
        b.ins().jump(merge_blk, &[slow_res.into()]);
    } else {
        emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);
    }

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[allow(clippy::too_many_arguments)]
fn emit_int_arith_binop(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    op: IntArithOp,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
    exc_block: &mut Option<Block>,
) -> Result<Value, String> {
    let both_i32 = ak.is_i32() && ck.is_i32();
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);
    let slow_blk = if both_i32 {
        None
    } else {
        let fast_blk = b.create_block();
        let slow = b.create_block();
        b.set_cold_block(slow);
        let both = if ak.is_i32() {
            emit_is_i32(b, c)
        } else if ck.is_i32() {
            emit_is_i32(b, a)
        } else {
            emit_both_i32(b, a, c)
        };
        b.ins().brif(both, fast_blk, &[], slow, &[]);
        b.switch_to_block(fast_blk);
        Some(slow)
    };

    let ai = b.ins().ireduce(types::I32, a);
    let ci = b.ins().ireduce(types::I32, c);
    let (res_i32, ovf) = match op {
        IntArithOp::Add => b.ins().sadd_overflow(ai, ci),
        IntArithOp::Sub => b.ins().ssub_overflow(ai, ci),
        IntArithOp::Mul => {
            let (prod, mut overflow) = b.ins().smul_overflow(ai, ci);
            let pos_const =
                ak.const_i32().is_some_and(|v| v > 0) || ck.const_i32().is_some_and(|v| v > 0);
            if !pos_const {
                let is_zero = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                let neg_bits = b.ins().bor(ai, ci);
                let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, neg_bits, 0);
                let neg_zero = b.ins().band(is_zero, any_neg);
                overflow = b.ins().bor(overflow, neg_zero);
            }
            (prod, overflow)
        }
    };
    let boxed = emit_box_i32(b, res_i32);

    if let Some(slow_blk) = slow_blk {
        // Reuse the runtime slow path on overflow (or `-0.0` in Mul) instead of
        // duplicating f64 fallback blocks.
        b.ins().brif(ovf, slow_blk, &[], merge_blk, &[boxed.into()]);

        b.switch_to_block(slow_blk);
        let slow_fn = refs.helper(b.func, slow_helper)?;
        if !(ak.is_non_object_prim() && ck.is_non_object_prim()) {
            roots.spill(b);
        }
        let call = b.ins().call(slow_fn, &[ctx, a, c]);
        let slow_res = b.inst_results(call)[0];
        if ak.is_number() && ck.is_number() {
            b.ins().jump(merge_blk, &[slow_res.into()]);
        } else {
            emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);
        }
    } else {
        let ovf_blk = b.create_block();
        b.set_cold_block(ovf_blk);
        b.ins().brif(ovf, ovf_blk, &[], merge_blk, &[boxed.into()]);

        // Inline f64 promotion on i32 overflow (or `-0.0` in Mul) without a C call.
        b.switch_to_block(ovf_blk);
        let af = b.ins().fcvt_from_sint(types::F64, ai);
        let cf = b.ins().fcvt_from_sint(types::F64, ci);
        let rf = match op {
            IntArithOp::Add => b.ins().fadd(af, cf),
            IntArithOp::Sub => b.ins().fsub(af, cf),
            IntArithOp::Mul => b.ins().fmul(af, cf),
        };
        let f_bits = b.ins().bitcast(types::I64, MachMemFlags::new(), rf);
        b.ins().jump(merge_blk, &[f_bits.into()]);
    }

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[allow(clippy::too_many_arguments)]
fn emit_int_arith_imm(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    ak: KnownVal,
    imm: i32,
    is_add: bool,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
    exc_block: &mut Option<Block>,
) -> Result<Value, String> {
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);
    let slow_blk = if ak.is_i32() {
        None
    } else {
        let fast_blk = b.create_block();
        let slow = b.create_block();
        b.set_cold_block(slow);
        let is_int = emit_is_i32(b, a);
        b.ins().brif(is_int, fast_blk, &[], slow, &[]);
        b.switch_to_block(fast_blk);
        Some(slow)
    };

    let ai = b.ins().ireduce(types::I32, a);
    let imm_v = b.ins().iconst(types::I32, imm as i64);
    let (res_i32, ovf) = if is_add {
        b.ins().sadd_overflow(ai, imm_v)
    } else {
        b.ins().ssub_overflow(ai, imm_v)
    };
    let boxed = emit_box_i32(b, res_i32);

    if let Some(slow_blk) = slow_blk {
        // Reuse the runtime slow path on overflow instead of duplicating f64 fallback blocks.
        b.ins().brif(ovf, slow_blk, &[], merge_blk, &[boxed.into()]);

        b.switch_to_block(slow_blk);
        let slow_fn = refs.helper(b.func, slow_helper)?;
        let boxed_imm = b
            .ins()
            .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
        if !ak.is_non_object_prim() {
            roots.spill(b);
        }
        let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
        let slow_res = b.inst_results(call)[0];
        if ak.is_number() {
            b.ins().jump(merge_blk, &[slow_res.into()]);
        } else {
            emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);
        }
    } else {
        let ovf_blk = b.create_block();
        b.set_cold_block(ovf_blk);
        b.ins().brif(ovf, ovf_blk, &[], merge_blk, &[boxed.into()]);

        // Inline f64 promotion on i32 overflow without a C call.
        b.switch_to_block(ovf_blk);
        let af = b.ins().fcvt_from_sint(types::F64, ai);
        let cf = b.ins().fcvt_from_sint(types::F64, imm_v);
        let rf = if is_add {
            b.ins().fadd(af, cf)
        } else {
            b.ins().fsub(af, cf)
        };
        let f_bits = b.ins().bitcast(types::I64, MachMemFlags::new(), rf);
        b.ins().jump(merge_blk, &[f_bits.into()]);
    }

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[allow(clippy::too_many_arguments)]
fn emit_int_inc_dec(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    ak: KnownVal,
    is_inc: bool,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
    exc_block: &mut Option<Block>,
) -> Result<Value, String> {
    let ovf_val = if is_inc {
        JsValue::from_f64(f64::from(i32::MAX) + 1.0)
    } else {
        JsValue::from_f64(f64::from(i32::MIN) - 1.0)
    };

    if ak.is_i32() {
        let ai = b.ins().ireduce(types::I32, a);
        let one = b.ins().iconst(types::I32, 1);
        let (res_i32, ovf) = if is_inc {
            b.ins().sadd_overflow(ai, one)
        } else {
            b.ins().ssub_overflow(ai, one)
        };
        let boxed = emit_box_i32(b, res_i32);
        let ovf_bits = b.ins().iconst(types::I64, ovf_val.raw_bits() as i64);
        return Ok(b.ins().select(ovf, ovf_bits, boxed));
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let is_int = emit_is_i32(b, a);
    b.ins().brif(is_int, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let one = b.ins().iconst(types::I32, 1);
    let (res_i32, ovf) = if is_inc {
        b.ins().sadd_overflow(ai, one)
    } else {
        b.ins().ssub_overflow(ai, one)
    };
    let boxed = emit_box_i32(b, res_i32);
    let ovf_bits = b.ins().iconst(types::I64, ovf_val.raw_bits() as i64);
    let fast_res = b.ins().select(ovf, ovf_bits, boxed);
    b.ins().jump(merge_blk, &[fast_res.into()]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, slow_helper)?;
    if !ak.is_non_object_prim() {
        roots.spill(b);
    }
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let slow_res = b.inst_results(call)[0];
    if ak.is_number() {
        b.ins().jump(merge_blk, &[slow_res.into()]);
    } else {
        emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);
    }

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[derive(Clone, Copy)]
enum UpvalIntOp {
    AddImm(i32),
    SubImm(i32),
    Inc,
    Dec,
}

/// Fuses `GetUpval` + integer immediate add/sub/inc/dec + `SetUpval` on the
/// same upvalue cell.
///
/// The `i32` fast path runs no runtime call, so `addr` remains valid and the
/// updated value is written directly to `[addr]`. The cold fallback reloads
/// `ctx->upvalues_ptr` after the runtime helper returns because JS coercion or
/// GC may have reallocated `Heap::upvalues`.
#[allow(clippy::too_many_arguments)]
fn emit_fused_upval_int_arith(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    ptr_ty: types::Type,
    upvalues_ptr_offset: i32,
    addr: Value,
    off: Value,
    val: Value,
    op: UpvalIntOp,
    refs: &mut FuncRefs<'_>,
    exc_block: &mut Option<Block>,
) -> Result<Value, String> {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let is_int = emit_is_i32(b, val);
    b.ins().brif(is_int, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, val);
    match op {
        UpvalIntOp::AddImm(imm) | UpvalIntOp::SubImm(imm) => {
            let is_add = matches!(op, UpvalIntOp::AddImm(_));
            let imm_v = b.ins().iconst(types::I32, imm as i64);
            let (res_i32, ovf) = if is_add {
                b.ins().sadd_overflow(ai, imm_v)
            } else {
                b.ins().ssub_overflow(ai, imm_v)
            };
            let store_blk = b.create_block();
            b.ins().brif(ovf, slow_blk, &[], store_blk, &[]);

            b.switch_to_block(store_blk);
            let boxed = emit_box_i32(b, res_i32);
            b.ins().store(MachMemFlags::trusted(), boxed, addr, 0);
            b.ins().jump(merge_blk, &[boxed.into()]);
        }
        UpvalIntOp::Inc | UpvalIntOp::Dec => {
            let is_inc = matches!(op, UpvalIntOp::Inc);
            let one = b.ins().iconst(types::I32, 1);
            let (res_i32, ovf) = if is_inc {
                b.ins().sadd_overflow(ai, one)
            } else {
                b.ins().ssub_overflow(ai, one)
            };
            let boxed = emit_box_i32(b, res_i32);
            let ovf_val = if is_inc {
                JsValue::from_f64(f64::from(i32::MAX) + 1.0)
            } else {
                JsValue::from_f64(f64::from(i32::MIN) - 1.0)
            };
            let ovf_bits = b.ins().iconst(types::I64, ovf_val.raw_bits() as i64);
            let fast_res = b.ins().select(ovf, ovf_bits, boxed);
            b.ins().store(MachMemFlags::trusted(), fast_res, addr, 0);
            b.ins().jump(merge_blk, &[fast_res.into()]);
        }
    }

    b.switch_to_block(slow_blk);
    let slow_res = match op {
        UpvalIntOp::AddImm(imm) => {
            let slow_fn = refs.helper(b.func, Helper::Add)?;
            let boxed_imm = b
                .ins()
                .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
            roots.spill_if_object(b, &[val]);
            let call = b.ins().call(slow_fn, &[ctx, val, boxed_imm]);
            b.inst_results(call)[0]
        }
        UpvalIntOp::SubImm(imm) => {
            let slow_fn = refs.helper(b.func, Helper::Sub)?;
            let boxed_imm = b
                .ins()
                .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
            roots.spill(b);
            let call = b.ins().call(slow_fn, &[ctx, val, boxed_imm]);
            b.inst_results(call)[0]
        }
        UpvalIntOp::Inc => {
            let slow_fn = refs.helper(b.func, Helper::Inc)?;
            roots.spill(b);
            let call = b.ins().call(slow_fn, &[ctx, val]);
            b.inst_results(call)[0]
        }
        UpvalIntOp::Dec => {
            let slow_fn = refs.helper(b.func, Helper::Dec)?;
            roots.spill(b);
            let call = b.ins().call(slow_fn, &[ctx, val]);
            b.inst_results(call)[0]
        }
    };
    let slow_store_blk = b.create_block();
    b.set_cold_block(slow_store_blk);
    emit_exc_check_or_jump(b, slow_res, exc_block, slow_store_blk, &[]);

    b.switch_to_block(slow_store_blk);
    let slow_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, upvalues_ptr_offset);
    let slow_addr = b.ins().iadd(slow_base, off);
    b.ins()
        .store(MachMemFlags::trusted(), slow_res, slow_addr, 0);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[derive(Clone, Copy)]
enum BitOp {
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[allow(clippy::too_many_arguments)]
fn emit_bit_binop(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    op: BitOp,
    uses_floats: bool,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    let emit_f64_fast = matches!(op, BitOp::Or) || uses_floats;
    let fast_blk = b.create_block();
    let f64_check_blk = emit_f64_fast.then(|| b.create_block());
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let both = emit_both_i32(b, a, c);
    b.ins()
        .brif(both, fast_blk, &[], f64_check_blk.unwrap_or(slow_blk), &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let ci = b.ins().ireduce(types::I32, c);
    let res_i32 = match op {
        BitOp::And => b.ins().band(ai, ci),
        BitOp::Or => b.ins().bor(ai, ci),
        BitOp::Xor => b.ins().bxor(ai, ci),
        BitOp::Shl => {
            let amt = b.ins().band_imm_s(ci, 0x1f);
            b.ins().ishl(ai, amt)
        }
        BitOp::Shr => {
            let amt = b.ins().band_imm_s(ci, 0x1f);
            b.ins().sshr(ai, amt)
        }
    };
    let boxed = emit_box_i32(b, res_i32);
    b.ins().jump(merge_blk, &[boxed.into()]);

    // Fast path for `(f64_expr) | 0` (common after i32 overflow in integer-masked loops)
    // and bitwise ops in float-using functions: when `a` is a finite f64 within
    // `[-2^62, 2^62]` and `c` is `i32`, `trunc(a) as i64 as i32` matches ECMA-262
    // `ToInt32` exactly with zero C calls.
    if let Some(f64_check_blk) = f64_check_blk {
        let range_blk = b.create_block();
        let f64_fast_blk = b.create_block();

        b.switch_to_block(f64_check_blk);
        let a_is_f64 = b
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThan, a, INT_TAG as i64);
        let c_is_i32 = emit_is_i32(b, c);
        let f64_i32 = b.ins().band(a_is_f64, c_is_i32);
        b.ins().brif(f64_i32, range_blk, &[], slow_blk, &[]);

        b.switch_to_block(range_blk);
        let fa = b.ins().bitcast(types::F64, MachMemFlags::new(), a);
        let lo = b.ins().f64const(-4_611_686_018_427_387_904.0_f64);
        let hi = b.ins().f64const(4_611_686_018_427_387_904.0_f64);
        let ge_lo = b.ins().fcmp(FloatCC::GreaterThanOrEqual, fa, lo);
        let le_hi = b.ins().fcmp(FloatCC::LessThanOrEqual, fa, hi);
        let in_range = b.ins().band(ge_lo, le_hi);
        b.ins().brif(in_range, f64_fast_blk, &[], slow_blk, &[]);

        b.switch_to_block(f64_fast_blk);
        let ai64 = b.ins().fcvt_to_sint(types::I64, fa);
        let ai_f = b.ins().ireduce(types::I32, ai64);
        let ci_f = b.ins().ireduce(types::I32, c);
        let res_f_i32 = match op {
            BitOp::And => b.ins().band(ai_f, ci_f),
            BitOp::Or => b.ins().bor(ai_f, ci_f),
            BitOp::Xor => b.ins().bxor(ai_f, ci_f),
            BitOp::Shl => {
                let amt = b.ins().band_imm_s(ci_f, 0x1f);
                b.ins().ishl(ai_f, amt)
            }
            BitOp::Shr => {
                let amt = b.ins().band_imm_s(ci_f, 0x1f);
                b.ins().sshr(ai_f, amt)
            }
        };
        let boxed_f = emit_box_i32(b, res_f_i32);
        b.ins().jump(merge_blk, &[boxed_f.into()]);
    }

    b.switch_to_block(slow_blk);
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_bitnot_fast(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    slow_fn: FuncRef,
    exc_block: &mut Option<Block>,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let is_int = emit_is_i32(b, a);
    b.ins().brif(is_int, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let not_v = b.ins().bnot(ai);
    let boxed = emit_box_i32(b, not_v);
    b.ins().jump(merge_blk, &[boxed.into()]);

    b.switch_to_block(slow_blk);
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_float_cmp(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    exc_block: &mut Option<Block>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    fcc: FloatCC,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
) -> Result<Value, String> {
    if ak.is_number() && ck.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = emit_number_to_f64(b, c);
        return Ok(b.ins().fcmp(fcc, af, cf));
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let both = if ak.is_number() {
        emit_is_number(b, c)
    } else if ck.is_number() {
        emit_is_number(b, a)
    } else {
        emit_both_numbers(b, a, c)
    };
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let af = emit_number_to_f64(b, a);
    let cf = emit_number_to_f64(b, c);
    let cmp = b.ins().fcmp(fcc, af, cf);
    b.ins().jump(merge_blk, &[cmp.into()]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, slow_helper)?;
    let nz = emit_relational_cmp(b, roots, exc_block, ctx, a, c, slow_fn);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[allow(clippy::too_many_arguments)]
fn emit_float_cmp_br(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    exc_block: &mut Option<Block>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    fcc: FloatCC,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
    true_blk: Block,
    false_blk: Block,
) -> Result<(), String> {
    if ak.is_number() && ck.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = emit_number_to_f64(b, c);
        let cmp = b.ins().fcmp(fcc, af, cf);
        b.ins().brif(cmp, true_blk, &[], false_blk, &[]);
        return Ok(());
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);

    let both = if ak.is_number() {
        emit_is_number(b, c)
    } else if ck.is_number() {
        emit_is_number(b, a)
    } else {
        emit_both_numbers(b, a, c)
    };
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let af = emit_number_to_f64(b, a);
    let cf = emit_number_to_f64(b, c);
    let cmp = b.ins().fcmp(fcc, af, cf);
    b.ins().brif(cmp, true_blk, &[], false_blk, &[]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, slow_helper)?;
    let nz = emit_relational_cmp(b, roots, exc_block, ctx, a, c, slow_fn);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_float_lt_imm_br(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    exc_block: &mut Option<Block>,
    ctx: Value,
    a: Value,
    ak: KnownVal,
    imm: i32,
    refs: &mut FuncRefs<'_>,
    true_blk: Block,
    false_blk: Block,
) -> Result<(), String> {
    if ak.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = b.ins().f64const(f64::from(imm));
        let cmp = b.ins().fcmp(FloatCC::LessThan, af, cf);
        b.ins().brif(cmp, true_blk, &[], false_blk, &[]);
        return Ok(());
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);

    let is_num = emit_is_number(b, a);
    b.ins().brif(is_num, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let af = emit_number_to_f64(b, a);
    let cf = b.ins().f64const(f64::from(imm));
    let cmp = b.ins().fcmp(FloatCC::LessThan, af, cf);
    b.ins().brif(cmp, true_blk, &[], false_blk, &[]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, Helper::Lt)?;
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    let nz = emit_relational_cmp(b, roots, exc_block, ctx, a, boxed_imm, slow_fn);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_int_cmp(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    exc_block: &mut Option<Block>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    cc: IntCC,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
) -> Result<Value, String> {
    if ak.is_i32() && ck.is_i32() {
        let ai = b.ins().ireduce(types::I32, a);
        let ci = b.ins().ireduce(types::I32, c);
        return Ok(b.ins().icmp(cc, ai, ci));
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let both = if ak.is_i32() {
        emit_is_i32(b, c)
    } else if ck.is_i32() {
        emit_is_i32(b, a)
    } else {
        emit_both_i32(b, a, c)
    };
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let ci = b.ins().ireduce(types::I32, c);
    let cmp = b.ins().icmp(cc, ai, ci);
    b.ins().jump(merge_blk, &[cmp.into()]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, slow_helper)?;
    let nz = emit_relational_cmp(b, roots, exc_block, ctx, a, c, slow_fn);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[allow(clippy::too_many_arguments)]
fn emit_int_cmp_br(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    exc_block: &mut Option<Block>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    cc: IntCC,
    refs: &mut FuncRefs<'_>,
    slow_helper: Helper,
    true_blk: Block,
    false_blk: Block,
) -> Result<(), String> {
    if ak.is_i32() && ck.is_i32() {
        let ai = b.ins().ireduce(types::I32, a);
        let ci = b.ins().ireduce(types::I32, c);
        let cmp = b.ins().icmp(cc, ai, ci);
        b.ins().brif(cmp, true_blk, &[], false_blk, &[]);
        return Ok(());
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);

    let both = if ak.is_i32() {
        emit_is_i32(b, c)
    } else if ck.is_i32() {
        emit_is_i32(b, a)
    } else {
        emit_both_i32(b, a, c)
    };
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let ci = b.ins().ireduce(types::I32, c);
    let cmp = b.ins().icmp(cc, ai, ci);
    b.ins().brif(cmp, true_blk, &[], false_blk, &[]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, slow_helper)?;
    let nz = emit_relational_cmp(b, roots, exc_block, ctx, a, c, slow_fn);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_int_lt_imm_br(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    exc_block: &mut Option<Block>,
    ctx: Value,
    a: Value,
    ak: KnownVal,
    imm: i32,
    refs: &mut FuncRefs<'_>,
    true_blk: Block,
    false_blk: Block,
) -> Result<(), String> {
    if ak.is_i32() {
        let ai = b.ins().ireduce(types::I32, a);
        let cmp = b.ins().icmp_imm_s(IntCC::SignedLessThan, ai, imm as i64);
        b.ins().brif(cmp, true_blk, &[], false_blk, &[]);
        return Ok(());
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);

    let is_int = emit_is_i32(b, a);
    b.ins().brif(is_int, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let cmp = b.ins().icmp_imm_s(IntCC::SignedLessThan, ai, imm as i64);
    b.ins().brif(cmp, true_blk, &[], false_blk, &[]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, Helper::Lt)?;
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    let nz = emit_relational_cmp(b, roots, exc_block, ctx, a, boxed_imm, slow_fn);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_strict_eq(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    refs: &mut FuncRefs<'_>,
) -> Result<Value, String> {
    if ak.is_i32() && ck.is_i32() {
        return Ok(b.ins().icmp(IntCC::Equal, a, c));
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let both = if ak.is_i32() {
        emit_is_i32(b, c)
    } else if ck.is_i32() {
        emit_is_i32(b, a)
    } else {
        emit_both_i32(b, a, c)
    };
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let eq = b.ins().icmp(IntCC::Equal, a, c);
    b.ins().jump(merge_blk, &[eq.into()]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, Helper::StrictEq)?;
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(merge_blk);
    Ok(b.block_params(merge_blk)[0])
}

#[allow(clippy::too_many_arguments)]
fn emit_strict_eq_br(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    refs: &mut FuncRefs<'_>,
    true_blk: Block,
    false_blk: Block,
) -> Result<(), String> {
    if ak.is_i32() && ck.is_i32() {
        let eq = b.ins().icmp(IntCC::Equal, a, c);
        b.ins().brif(eq, true_blk, &[], false_blk, &[]);
        return Ok(());
    }

    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);

    let both = if ak.is_i32() {
        emit_is_i32(b, c)
    } else if ck.is_i32() {
        emit_is_i32(b, a)
    } else {
        emit_both_i32(b, a, c)
    };
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let eq = b.ins().icmp(IntCC::Equal, a, c);
    b.ins().brif(eq, true_blk, &[], false_blk, &[]);

    b.switch_to_block(slow_blk);
    let slow_fn = refs.helper(b.func, Helper::StrictEq)?;
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
    Ok(())
}

fn emit_to_bool(b: &mut FunctionBuilder<'_>, ctx: Value, val: Value, slow_fn: FuncRef) -> Value {
    let bool_blk = b.create_block();
    let check_int_blk = b.create_block();
    let int_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let masked = b.ins().band_imm_s(val, !1i64);
    let is_bool = b
        .ins()
        .icmp_imm_s(IntCC::Equal, masked, JsValue::FALSE.raw_bits() as i64);
    b.ins().brif(is_bool, bool_blk, &[], check_int_blk, &[]);

    b.switch_to_block(bool_blk);
    let bit0 = b.ins().band_imm_s(val, 1);
    let bval = b.ins().icmp_imm_s(IntCC::NotEqual, bit0, 0);
    b.ins().jump(merge_blk, &[bval.into()]);

    b.switch_to_block(check_int_blk);
    let is_int = emit_is_i32(b, val);
    b.ins().brif(is_int, int_blk, &[], slow_blk, &[]);

    b.switch_to_block(int_blk);
    let i = b.ins().ireduce(types::I32, val);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, i, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(slow_blk);
    let call = b.ins().call(slow_fn, &[ctx, val]);
    let rv = b.inst_results(call)[0];
    let res = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().jump(merge_blk, &[res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_to_bool_br(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    val: Value,
    slow_fn: FuncRef,
    true_blk: Block,
    false_blk: Block,
) {
    let bool_blk = b.create_block();
    let check_int_blk = b.create_block();
    let int_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);

    let masked = b.ins().band_imm_s(val, !1i64);
    let is_bool = b
        .ins()
        .icmp_imm_s(IntCC::Equal, masked, JsValue::FALSE.raw_bits() as i64);
    b.ins().brif(is_bool, bool_blk, &[], check_int_blk, &[]);

    b.switch_to_block(bool_blk);
    let bit0 = b.ins().band_imm_s(val, 1);
    let bval = b.ins().icmp_imm_s(IntCC::NotEqual, bit0, 0);
    b.ins().brif(bval, true_blk, &[], false_blk, &[]);

    b.switch_to_block(check_int_blk);
    let is_int = emit_is_i32(b, val);
    b.ins().brif(is_int, int_blk, &[], slow_blk, &[]);

    b.switch_to_block(int_blk);
    let i = b.ins().ireduce(types::I32, val);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, i, 0);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);

    b.switch_to_block(slow_blk);
    let call = b.ins().call(slow_fn, &[ctx, val]);
    let rv = b.inst_results(call)[0];
    let res = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().brif(res, true_blk, &[], false_blk, &[]);
}

/// Inspects the known value kind of `reg` at `pc` inside [`lower_function`].
/// Uses forward dataflow facts when available, or falls back to a tiny
/// intra-block backward scan over pure constant loads in `cold_fallback` mode.
fn local_arg_known_val(
    proto: &FunctionProto,
    constants: &[ConstValue],
    pc_blocks: &[Option<Block>],
    pc: usize,
    reg: u16,
    known: &KnownValScratch,
) -> KnownVal {
    if known.num_regs > 0 {
        return known.get(reg);
    }
    let mut p = pc;
    while p > 0 && pc_blocks[p].is_none() {
        p -= 1;
        match proto.code[p] {
            Instr::LoadInt { dst, imm } if dst == reg => return KnownVal::ConstI32(imm),
            Instr::LoadConst { dst, idx } if dst == reg => {
                return match constants.get(idx as usize) {
                    Some(ConstValue::Int(i)) => KnownVal::ConstI32(*i),
                    Some(ConstValue::Float(_)) => KnownVal::Number,
                    Some(ConstValue::Bool(_) | ConstValue::Null | ConstValue::Undefined) => {
                        KnownVal::OtherPrim
                    }
                    Some(ConstValue::Str(_)) => KnownVal::String,
                    _ => KnownVal::Any,
                };
            }
            Instr::LoadInt { .. } | Instr::LoadConst { .. } | Instr::Nop => {}
            Instr::LoadUndef { dst }
            | Instr::LoadNull { dst }
            | Instr::LoadTrue { dst }
            | Instr::LoadFalse { dst } => {
                if dst == reg {
                    return KnownVal::OtherPrim;
                }
            }
            _ => break,
        }
    }
    KnownVal::Any
}

/// Branches to `bound_blk` while the global binding of the name of the top-level function
/// `proto_id` holds that function, and otherwise to `unbound_blk`. The binding is checked
/// only when the global version differs from the version that the last check recorded.
fn emit_known_bound_guard(
    b: &mut FunctionBuilder<'_>,
    known_bound: FuncRef,
    ctx_val: Value,
    ptr_ty: types::Type,
    proto_id: u32,
    bound_blk: Block,
    unbound_blk: Block,
) {
    let check_blk = b.create_block();
    b.set_cold_block(check_blk);
    let ver_ptr = b.ins().load(
        ptr_ty,
        MachMemFlags::trusted(),
        ctx_val,
        core::mem::offset_of!(AotContext, globals_version_ptr) as i32,
    );
    let ver = b
        .ins()
        .load(types::I64, MachMemFlags::trusted(), ver_ptr, 0);
    let guard_ptr = b.ins().load(
        ptr_ty,
        MachMemFlags::trusted(),
        ctx_val,
        core::mem::offset_of!(AotContext, known_guard_ptr) as i32,
    );
    let guard = b.ins().load(
        types::I64,
        MachMemFlags::trusted(),
        guard_ptr,
        (proto_id as i32) * 8,
    );
    let same = b.ins().icmp(IntCC::Equal, ver, guard);
    b.ins().brif(same, bound_blk, &[], check_blk, &[]);

    b.switch_to_block(check_blk);
    let pid = b.ins().iconst(types::I32, i64::from(proto_id));
    let call = b.ins().call(known_bound, &[ctx_val, pid]);
    let bound = b.inst_results(call)[0];
    b.ins().brif(bound, bound_blk, &[], unbound_blk, &[]);
}

/// Emits an inline direct call to an unboxed twin at a single-site
/// `Instr::CallKnown` whose NaN-boxed wrapper was skipped, jumping to
/// `done_blk` with the NaN-boxed result on every non-exception path.
#[allow(clippy::too_many_arguments)]
fn emit_inline_direct_twin_call(
    b: &mut FunctionBuilder<'_>,
    refs: &mut FuncRefs<'_>,
    roots: &RootFrame<'_>,
    args_slot: Option<StackSlot>,
    vars: &[Variable],
    ctx_val: Value,
    target_proto: u32,
    twin: DirectTwin,
    args_start: u16,
    argc: u16,
    arg_known: &[KnownVal],
    exc_block: &mut Option<Block>,
    done_blk: Block,
    ptr_ty: types::Type,
) -> Result<(), String> {
    let arity = argc as usize;
    match twin {
        DirectTwin::I32(twin) => {
            let twin_ref = refs.direct_twin(b.func, target_proto as usize, twin.id);
            let mut arg_vals = [ctx_val; MAX_DIRECT_ARITY as usize];
            for i in 0..arity {
                if arg_known[i].const_i32().is_none() {
                    arg_vals[i] = b.use_var(vars[args_start as usize + i]);
                }
            }

            let ret_fast_blk = b.create_block();
            let fallback_blk = b.create_block();
            b.set_cold_block(fallback_blk);

            let mut all_int: Option<Value> = None;
            for i in 0..arity {
                if arg_known[i].is_i32() {
                    continue;
                }
                let ok = emit_is_i32(b, arg_vals[i]);
                all_int = Some(match all_int {
                    Some(prev) => b.ins().band(prev, ok),
                    None => ok,
                });
            }
            if let Some(cond) = all_int {
                let fast_call_blk = b.create_block();
                b.ins().brif(cond, fast_call_blk, &[], fallback_blk, &[]);
                b.switch_to_block(fast_call_blk);
            }

            if twin.guard_push {
                let h = refs.helper(b.func, Helper::ArrayPushIntact)?;
                let call = b.ins().call(h, &[ctx_val]);
                let intact = b.inst_results(call)[0];
                let push_blk = b.create_block();
                b.ins().brif(intact, push_blk, &[], fallback_blk, &[]);
                b.switch_to_block(push_blk);
            }
            let mut i32_args = [ctx_val; MAX_DIRECT_ARITY as usize];
            for i in 0..arity {
                i32_args[i] = match arg_known[i].const_i32() {
                    Some(imm) => b.ins().iconst(types::I32, i64::from(imm)),
                    None => b.ins().ireduce(types::I32, arg_vals[i]),
                };
            }
            let raw = twin.call(b, twin_ref, &i32_args[..arity]);
            let is_deopt = b.ins().icmp_imm_s(IntCC::SignedLessThan, raw, 0);
            b.ins().brif(is_deopt, fallback_blk, &[], ret_fast_blk, &[]);

            b.switch_to_block(ret_fast_blk);
            let boxed = b.ins().bor_imm_s(raw, INT_TAG as i64);
            b.ins().jump(done_blk, &[boxed.into()]);

            b.switch_to_block(fallback_blk);
            let h = refs.helper(b.func, Helper::CallKnown)?;
            let ptr = store_args_to_slot(b, args_slot, vars, args_start, argc, ptr_ty);
            let pid = b.ins().iconst(types::I32, i64::from(target_proto));
            let cnt = b.ins().iconst(types::I32, i64::from(argc));
            roots.spill(b);
            let call = b.ins().call(h, &[ctx_val, pid, ptr, cnt]);
            let res = b.inst_results(call)[0];
            emit_exc_check_or_jump(b, res, exc_block, done_blk, &[res.into()]);

            Ok(())
        }
        DirectTwin::F64(twin_id) => {
            let twin_ref = refs.direct_twin(b.func, target_proto as usize, twin_id);
            let mut arg_vals = [ctx_val; MAX_DIRECT_ARITY as usize];
            for i in 0..arity {
                if arg_known[i].const_i32().is_none() {
                    arg_vals[i] = b.use_var(vars[args_start as usize + i]);
                }
            }

            let mut all_num: Option<Value> = None;
            for i in 0..arity {
                if arg_known[i].is_number() {
                    continue;
                }
                let ok = emit_is_number(b, arg_vals[i]);
                all_num = Some(match all_num {
                    Some(prev) => b.ins().band(prev, ok),
                    None => ok,
                });
            }

            let emit_f64_arg = |b: &mut FunctionBuilder<'_>, val: Value, k: KnownVal| -> Value {
                if let Some(imm) = k.const_i32() {
                    b.ins().f64const(f64::from(imm))
                } else if k.is_i32() {
                    let i = b.ins().ireduce(types::I32, val);
                    b.ins().fcvt_from_sint(types::F64, i)
                } else {
                    emit_number_to_f64(b, val)
                }
            };

            let Some(cond) = all_num else {
                // 0-arity or all arguments statically known numeric: pure-f64
                // twins never deopt or throw, so no fallback block is needed.
                let mut f64_args = [ctx_val; MAX_DIRECT_ARITY as usize];
                for i in 0..arity {
                    f64_args[i] = emit_f64_arg(b, arg_vals[i], arg_known[i]);
                }
                let call = b.ins().call(twin_ref, &f64_args[..arity]);
                let res_f64 = b.inst_results(call)[0];
                let boxed = emit_box_number(b, res_f64);
                b.ins().jump(done_blk, &[boxed.into()]);
                return Ok(());
            };

            let fast_call_blk = b.create_block();
            let fallback_blk = b.create_block();
            b.set_cold_block(fallback_blk);

            b.ins().brif(cond, fast_call_blk, &[], fallback_blk, &[]);

            b.switch_to_block(fast_call_blk);
            let mut f64_args = [ctx_val; MAX_DIRECT_ARITY as usize];
            for i in 0..arity {
                f64_args[i] = emit_f64_arg(b, arg_vals[i], arg_known[i]);
            }
            let call = b.ins().call(twin_ref, &f64_args[..arity]);
            let res_f64 = b.inst_results(call)[0];
            let boxed = emit_box_number(b, res_f64);
            b.ins().jump(done_blk, &[boxed.into()]);

            b.switch_to_block(fallback_blk);
            let h = refs.helper(b.func, Helper::CallKnown)?;
            let ptr = store_args_to_slot(b, args_slot, vars, args_start, argc, ptr_ty);
            let pid = b.ins().iconst(types::I32, i64::from(target_proto));
            let cnt = b.ins().iconst(types::I32, i64::from(argc));
            roots.spill(b);
            let call = b.ins().call(h, &[ctx_val, pid, ptr, cnt]);
            let res = b.inst_results(call)[0];
            emit_exc_check_or_jump(b, res, exc_block, done_blk, &[res.into()]);

            Ok(())
        }
    }
}

fn store_args_to_slot(
    b: &mut FunctionBuilder<'_>,
    slot: Option<StackSlot>,
    vars: &[Variable],
    start: u16,
    count: u16,
    ptr_ty: types::Type,
) -> Value {
    if count == 0 {
        return b.ins().iconst(ptr_ty, 0);
    }
    let ss = slot.expect("args stack slot");
    for i in 0..count {
        let v = b.use_var(vars[(start + i) as usize]);
        b.ins().stack_store(ptr_ty, v, ss, (i as i32) * 8);
    }
    b.ins().stack_addr(ptr_ty, ss, 0)
}
