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
        AbiParam, Block, BlockArg, FuncRef, Function, InstBuilder, MachMemFlags, Signature,
        StackSlot, StackSlotData, StackSlotKind, Value,
        condcodes::{FloatCC, IntCC},
        types,
    },
    isa::{self, TargetFrontendConfig, TargetIsa},
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{FuncId as ClFuncId, Linkage, Module, ModuleReloc};
use sje_compiler::{CompiledModule, ConstValue, FunctionProto, Instr};
use sje_runtime::{FastArrayView, FastObjectView, NativeRootFrame, ShapeIc};
use sje_value::{
    ARRAY_TAG, BIGINT_TAG, CANONICAL_NAN_BITS, ERROR_TAG, FUNCTION_TAG, INT_TAG, JsValue, MAP_TAG,
    NATIVE_FN_TAG, OBJECT_TAG, SET_TAG, SPECIAL_TAG, STRING_TAG, SYMBOL_TAG, TAG_MASK,
};

use sje_aot_rt::{AotContext, EXCEPTION_SENTINEL, LocalBufState};
use target_lexicon::{Architecture, Triple};

use crate::liveness::{LivenessScratch, RegSetTable};

pub use sje_aot_rt::MAX_DIRECT_ARITY;

/// Sentinel returned by unboxed `i32` specialized twins to trigger fallback
/// into the general NaN-boxed function body on integer overflow or `-0.0`.
/// Normal `i32` results are zero-extended (`uextend`), so bit 63 is 0 (`>= 0`)
/// and any negative `i64` signals deoptimization.
const I32_DEOPT_SENTINEL: i64 = -1;

// Compile-time layout assertions guaranteeing Cranelift's hardcoded struct offsets.
const _: () = {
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
            | Instr::ToString { .. }
            | Instr::In { .. }
            | Instr::InstanceOf { .. }
            | Instr::ArraySpread { .. }
            | Instr::GetProp { .. }
            | Instr::SetProp { .. }
            | Instr::GetElem { .. }
            | Instr::SetElem { .. }
            | Instr::DefineOwnProp { .. }
            | Instr::DefineDataProp { .. }
            | Instr::DeleteElem { .. }
            | Instr::CallKnown { .. }
            | Instr::Call { .. }
            | Instr::CallMethod { .. }
            | Instr::CallSpread { .. }
            | Instr::Construct { .. }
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

    /// Stores the registers to root for a cold loop-back-edge GC safepoint.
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
        || !proto.upvalues.is_empty()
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
                if !module.functions[proto_id as usize].upvalues.is_empty() =>
            {
                return false;
            }
            Instr::GetGlobalOrUndef { .. }
            | Instr::ReboxLocalCell { .. }
            | Instr::LoadNewTarget { .. }
            | Instr::LoadArguments { .. }
            | Instr::FreezeObject { .. }
            | Instr::GetTemplateObject { .. }
            | Instr::ToPropKey { .. }
            | Instr::SetHomeObject { .. }
            | Instr::SetSuperCtor { .. }
            | Instr::SetFieldInit { .. }
            | Instr::SuperCall { .. }
            | Instr::GetSuperProp { .. }
            | Instr::GetSuperElem { .. }
            | Instr::AllocPrivateBrand { .. }
            | Instr::DefinePrivate { .. }
            | Instr::GetPrivate { .. }
            | Instr::SetPrivate { .. }
            | Instr::HasPrivate { .. }
            | Instr::PushWith { .. }
            | Instr::PopWith
            | Instr::GetWithVar { .. }
            | Instr::SetWithVar { .. }
            | Instr::Dispose { .. }
            | Instr::MakeSuppressedError { .. }
            | Instr::ThrowTypeError { .. }
            | Instr::CallWithThis { .. }
            | Instr::GetIterator { .. }
            | Instr::IterStep { .. }
            | Instr::IterClose { .. }
            | Instr::Yield { .. }
            | Instr::Await { .. }
            | Instr::NewRegExp { .. }
            | Instr::ImportModule { .. }
            | Instr::DynamicImport { .. }
            | Instr::LoadImportMeta { .. }
            | Instr::ExportBinding { .. }
            | Instr::ReexportBinding { .. }
            | Instr::ExportStar { .. } => return false,
            _ => {}
        }
    }
    true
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
fn is_pure_int_body(proto_id: u32, proto: &FunctionProto) -> bool {
    if proto_id == 0 || proto.arity == 0 {
        return false;
    }
    for &instr in &proto.code {
        match instr {
            Instr::LoadInt { .. }
            | Instr::Move { .. }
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum PureF64RegTy {
    Invalid,
    F64,
    I32,
    Bool,
}

struct PureF64Plan {
    entry_states: Vec<Option<Vec<PureF64RegTy>>>,
    is_target: Vec<bool>,
    reg_uses_f64: Vec<bool>,
    reg_uses_i32: Vec<bool>,
    reg_uses_bool: Vec<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PureF64CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
}

impl PureF64CmpOp {
    #[inline]
    fn negate(self) -> Self {
        match self {
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }
}

#[inline]
fn refine_opt_i32_cmp(
    ranges: &mut [Option<I32Range>],
    op: PureF64CmpOp,
    lhs: u16,
    rhs: u16,
) -> bool {
    let (Some(a), Some(b)) = (ranges[lhs as usize], ranges[rhs as usize]) else {
        return true;
    };
    let mut pair = [a, b];
    let feasible = match op {
        PureF64CmpOp::Lt => refine_lt(&mut pair, 0, 1),
        PureF64CmpOp::Le => refine_le(&mut pair, 0, 1),
        PureF64CmpOp::Gt => refine_gt(&mut pair, 0, 1),
        PureF64CmpOp::Ge => refine_ge(&mut pair, 0, 1),
    };
    if feasible {
        if lhs == rhs {
            // `lhs` and `rhs` alias; only valid if comparison allows equality.
            return matches!(op, PureF64CmpOp::Le | PureF64CmpOp::Ge);
        }
        ranges[lhs as usize] = Some(pair[0]);
        ranges[rhs as usize] = Some(pair[1]);
    }
    feasible
}

#[inline]
fn refine_opt_i32_lt_imm(ranges: &mut [Option<I32Range>], lhs: u16, imm: i16) -> bool {
    let Some(a) = ranges[lhs as usize] else {
        return true;
    };
    let new_max = a.max.min(i32::from(imm) - 1);
    if a.min > new_max {
        return false;
    }
    ranges[lhs as usize] = Some(I32Range {
        min: a.min,
        max: new_max,
    });
    true
}

#[inline]
fn refine_opt_i32_ge_imm(ranges: &mut [Option<I32Range>], lhs: u16, imm: i16) -> bool {
    let Some(a) = ranges[lhs as usize] else {
        return true;
    };
    let new_min = a.min.max(i32::from(imm));
    if new_min > a.max {
        return false;
    }
    ranges[lhs as usize] = Some(I32Range {
        min: new_min,
        max: a.max,
    });
    true
}

/// Promotes integer-only loop counter registers in a validated `pure_f64`
/// function from `F64` to unboxed `I32` when every definition is an integer
/// constant or `Inc`/`Dec` and forward widening range analysis proves that no
/// `Inc`/`Dec` can ever overflow or underflow `i32`.
fn promote_pure_f64_i32_counters(
    compiled: &CompiledModule,
    proto: &FunctionProto,
    entry_states: &mut [Option<Vec<PureF64RegTy>>],
    is_target: &[bool],
    reg_uses_f64: &mut [bool],
    reg_uses_i32: &mut [bool],
    reg_uses_bool: &[bool],
) {
    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;
    let arity = proto.arity as usize;

    let mut cand = vec![false; num_regs];
    for r in arity..num_regs {
        cand[r] = !reg_uses_bool[r];
    }
    let mut has_inc_or_dec = vec![false; num_regs];

    for (start_pc, entry) in entry_states.iter().enumerate() {
        if entry.is_none() {
            continue;
        }
        let mut pc = start_pc;
        loop {
            if pc >= code_len || (pc > start_pc && is_target[pc]) {
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { .. } => {}
                Instr::LoadConst { dst, idx } => {
                    if !matches!(compiled.constants[idx as usize], ConstValue::Int(_)) {
                        cand[dst as usize] = false;
                    }
                }
                Instr::Inc { reg } | Instr::Dec { reg } => {
                    has_inc_or_dec[reg as usize] = true;
                }
                Instr::LoadTrue { dst }
                | Instr::LoadFalse { dst }
                | Instr::Move { dst, .. }
                | Instr::Add { dst, .. }
                | Instr::Sub { dst, .. }
                | Instr::Mul { dst, .. }
                | Instr::Div { dst, .. }
                | Instr::AddIntImm { dst, .. }
                | Instr::SubIntImm { dst, .. }
                | Instr::Neg { dst, .. }
                | Instr::Not { dst, .. }
                | Instr::Lt { dst, .. }
                | Instr::Le { dst, .. }
                | Instr::Gt { dst, .. }
                | Instr::Ge { dst, .. }
                | Instr::StrictEq { dst, .. }
                | Instr::StrictNe { dst, .. } => {
                    cand[dst as usize] = false;
                }
                Instr::Jump { .. } | Instr::Return { .. } => break,
                Instr::JumpIfFalse { .. }
                | Instr::JumpIfTrue { .. }
                | Instr::LtJumpFalse { .. }
                | Instr::LeJumpFalse { .. }
                | Instr::LtIntImmJumpFalse { .. }
                | Instr::Nop => {}
                _ => unreachable!("excluded by analyze_pure_f64_body"),
            }
            pc += 1;
        }
    }

    let mut any_cand = false;
    for r in 0..num_regs {
        cand[r] &= has_inc_or_dec[r];
        any_cand |= cand[r];
    }
    if !any_cand {
        return;
    }

    let mut target_slot = vec![u32::MAX; code_len];
    let mut target_count = 0usize;
    for pc in 0..code_len {
        if is_target[pc] && entry_states[pc].is_some() {
            target_slot[pc] = target_count as u32;
            target_count += 1;
        }
    }

    let mut entry_ranges: Vec<Option<I32Range>> = vec![None; target_count * num_regs];
    let mut block_reached = vec![false; target_count];
    block_reached[target_slot[0] as usize] = true;
    let mut worklist = vec![0usize];
    let mut ranges = vec![None; num_regs];
    let mut taken = vec![None; num_regs];

    let merge_ranges = |from_pc: usize,
                        target_pc: usize,
                        state: &[Option<I32Range>],
                        target_slot: &[u32],
                        entry_ranges: &mut [Option<I32Range>],
                        block_reached: &mut [bool],
                        worklist: &mut Vec<usize>| {
        let slot = target_slot[target_pc];
        if slot == u32::MAX {
            return;
        }
        let slot = slot as usize;
        let base = slot * num_regs;
        let dst_slice = &mut entry_ranges[base..base + num_regs];
        if !block_reached[slot] {
            dst_slice.copy_from_slice(state);
            block_reached[slot] = true;
            worklist.push(target_pc);
            return;
        }
        let widen = target_pc <= from_pc;
        let mut changed = false;
        for (dst, &src) in dst_slice.iter_mut().zip(state.iter()) {
            let merged = match (*dst, src) {
                (None, _) | (_, None) => None,
                (Some(a), Some(b)) => {
                    let mut lo = a.min.min(b.min);
                    let mut hi = a.max.max(b.max);
                    if widen {
                        if b.min < a.min {
                            lo = i32::MIN;
                        }
                        if b.max > a.max {
                            hi = i32::MAX;
                        }
                    }
                    Some(I32Range { min: lo, max: hi })
                }
            };
            if merged != *dst {
                *dst = merged;
                changed = true;
            }
        }
        if changed {
            worklist.push(target_pc);
        }
    };

    let clear_cmp_if_written = |last_cmp: &mut Option<(PureF64CmpOp, u16, u16, u16)>, reg: u16| {
        if let Some((_, cond, lhs, rhs)) = *last_cmp
            && (reg == cond || reg == lhs || reg == rhs)
        {
            *last_cmp = None;
        }
    };

    while let Some(start_pc) = worklist.pop() {
        let slot = target_slot[start_pc] as usize;
        let base = slot * num_regs;
        ranges.copy_from_slice(&entry_ranges[base..base + num_regs]);
        let mut last_cmp: Option<(PureF64CmpOp, u16, u16, u16)> = None;
        let mut pc = start_pc;
        loop {
            if pc >= code_len {
                break;
            }
            if pc > start_pc && is_target[pc] {
                merge_ranges(
                    pc - 1,
                    pc,
                    &ranges,
                    &target_slot,
                    &mut entry_ranges,
                    &mut block_reached,
                    &mut worklist,
                );
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { dst, imm } => {
                    ranges[dst as usize] = Some(I32Range::constant(imm));
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::LoadConst { dst, idx } => {
                    ranges[dst as usize] = match compiled.constants[idx as usize] {
                        ConstValue::Int(i) => Some(I32Range::constant(i)),
                        _ => None,
                    };
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::Move { dst, src } => {
                    ranges[dst as usize] = ranges[src as usize];
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::Inc { reg } => {
                    ranges[reg as usize] = match ranges[reg as usize] {
                        Some(r) if r.max < i32::MAX => Some(I32Range {
                            min: r.min + 1,
                            max: r.max + 1,
                        }),
                        _ => None,
                    };
                    clear_cmp_if_written(&mut last_cmp, reg);
                }
                Instr::Dec { reg } => {
                    ranges[reg as usize] = match ranges[reg as usize] {
                        Some(r) if r.min > i32::MIN => Some(I32Range {
                            min: r.min - 1,
                            max: r.max - 1,
                        }),
                        _ => None,
                    };
                    clear_cmp_if_written(&mut last_cmp, reg);
                }
                Instr::Lt { dst, lhs, rhs } => {
                    ranges[dst as usize] = None;
                    last_cmp = if dst != lhs && dst != rhs {
                        Some((PureF64CmpOp::Lt, dst, lhs, rhs))
                    } else {
                        None
                    };
                }
                Instr::Le { dst, lhs, rhs } => {
                    ranges[dst as usize] = None;
                    last_cmp = if dst != lhs && dst != rhs {
                        Some((PureF64CmpOp::Le, dst, lhs, rhs))
                    } else {
                        None
                    };
                }
                Instr::Gt { dst, lhs, rhs } => {
                    ranges[dst as usize] = None;
                    last_cmp = if dst != lhs && dst != rhs {
                        Some((PureF64CmpOp::Gt, dst, lhs, rhs))
                    } else {
                        None
                    };
                }
                Instr::Ge { dst, lhs, rhs } => {
                    ranges[dst as usize] = None;
                    last_cmp = if dst != lhs && dst != rhs {
                        Some((PureF64CmpOp::Ge, dst, lhs, rhs))
                    } else {
                        None
                    };
                }
                Instr::LoadTrue { dst }
                | Instr::LoadFalse { dst }
                | Instr::Add { dst, .. }
                | Instr::Sub { dst, .. }
                | Instr::Mul { dst, .. }
                | Instr::Div { dst, .. }
                | Instr::AddIntImm { dst, .. }
                | Instr::SubIntImm { dst, .. }
                | Instr::Neg { dst, .. }
                | Instr::Not { dst, .. }
                | Instr::StrictEq { dst, .. }
                | Instr::StrictNe { dst, .. } => {
                    ranges[dst as usize] = None;
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::Jump { target } => {
                    merge_ranges(
                        pc,
                        target as usize,
                        &ranges,
                        &target_slot,
                        &mut entry_ranges,
                        &mut block_reached,
                        &mut worklist,
                    );
                    break;
                }
                Instr::JumpIfFalse { cond, target } => {
                    if let Some((op, cmp_cond, lhs, rhs)) = last_cmp
                        && cmp_cond == cond
                    {
                        taken.copy_from_slice(&ranges);
                        if refine_opt_i32_cmp(&mut taken, op.negate(), lhs, rhs) {
                            merge_ranges(
                                pc,
                                target as usize,
                                &taken,
                                &target_slot,
                                &mut entry_ranges,
                                &mut block_reached,
                                &mut worklist,
                            );
                        }
                        if !refine_opt_i32_cmp(&mut ranges, op, lhs, rhs) {
                            break;
                        }
                    } else {
                        merge_ranges(
                            pc,
                            target as usize,
                            &ranges,
                            &target_slot,
                            &mut entry_ranges,
                            &mut block_reached,
                            &mut worklist,
                        );
                    }
                }
                Instr::JumpIfTrue { cond, target } => {
                    if let Some((op, cmp_cond, lhs, rhs)) = last_cmp
                        && cmp_cond == cond
                    {
                        taken.copy_from_slice(&ranges);
                        if refine_opt_i32_cmp(&mut taken, op, lhs, rhs) {
                            merge_ranges(
                                pc,
                                target as usize,
                                &taken,
                                &target_slot,
                                &mut entry_ranges,
                                &mut block_reached,
                                &mut worklist,
                            );
                        }
                        if !refine_opt_i32_cmp(&mut ranges, op.negate(), lhs, rhs) {
                            break;
                        }
                    } else {
                        merge_ranges(
                            pc,
                            target as usize,
                            &ranges,
                            &target_slot,
                            &mut entry_ranges,
                            &mut block_reached,
                            &mut worklist,
                        );
                    }
                }
                Instr::LtJumpFalse { lhs, rhs, target } => {
                    taken.copy_from_slice(&ranges);
                    if refine_opt_i32_cmp(&mut taken, PureF64CmpOp::Ge, lhs, rhs) {
                        merge_ranges(
                            pc,
                            target as usize,
                            &taken,
                            &target_slot,
                            &mut entry_ranges,
                            &mut block_reached,
                            &mut worklist,
                        );
                    }
                    if !refine_opt_i32_cmp(&mut ranges, PureF64CmpOp::Lt, lhs, rhs) {
                        break;
                    }
                }
                Instr::LeJumpFalse { lhs, rhs, target } => {
                    taken.copy_from_slice(&ranges);
                    if refine_opt_i32_cmp(&mut taken, PureF64CmpOp::Gt, lhs, rhs) {
                        merge_ranges(
                            pc,
                            target as usize,
                            &taken,
                            &target_slot,
                            &mut entry_ranges,
                            &mut block_reached,
                            &mut worklist,
                        );
                    }
                    if !refine_opt_i32_cmp(&mut ranges, PureF64CmpOp::Le, lhs, rhs) {
                        break;
                    }
                }
                Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                    taken.copy_from_slice(&ranges);
                    if refine_opt_i32_ge_imm(&mut taken, lhs, imm) {
                        merge_ranges(
                            pc,
                            target as usize,
                            &taken,
                            &target_slot,
                            &mut entry_ranges,
                            &mut block_reached,
                            &mut worklist,
                        );
                    }
                    if !refine_opt_i32_lt_imm(&mut ranges, lhs, imm) {
                        break;
                    }
                }
                Instr::Return { .. } => break,
                Instr::Nop => {}
                _ => unreachable!("excluded by analyze_pure_f64_body"),
            }
            pc += 1;
        }
    }

    // Verify every reachable read and Inc/Dec of each candidate register has a
    // proven non-overflowing i32 range at the fixed point.
    for (start_pc, &slot) in target_slot.iter().enumerate() {
        if slot == u32::MAX || !block_reached[slot as usize] {
            continue;
        }
        let base = (slot as usize) * num_regs;
        ranges.copy_from_slice(&entry_ranges[base..base + num_regs]);
        let mut last_cmp: Option<(PureF64CmpOp, u16, u16, u16)> = None;
        let mut pc = start_pc;
        let check_read = |reg: u16, ranges: &[Option<I32Range>], cand: &mut [bool]| {
            if cand[reg as usize] && ranges[reg as usize].is_none() {
                cand[reg as usize] = false;
            }
        };
        loop {
            if pc >= code_len || (pc > start_pc && is_target[pc]) {
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { dst, imm } => {
                    ranges[dst as usize] = Some(I32Range::constant(imm));
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::LoadConst { dst, idx } => {
                    ranges[dst as usize] = match compiled.constants[idx as usize] {
                        ConstValue::Int(i) => Some(I32Range::constant(i)),
                        _ => None,
                    };
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::Move { dst, src } => {
                    check_read(src, &ranges, &mut cand);
                    ranges[dst as usize] = ranges[src as usize];
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::Inc { reg } => {
                    if cand[reg as usize]
                        && !matches!(ranges[reg as usize], Some(r) if r.max < i32::MAX)
                    {
                        cand[reg as usize] = false;
                    }
                    ranges[reg as usize] = match ranges[reg as usize] {
                        Some(r) if r.max < i32::MAX => Some(I32Range {
                            min: r.min + 1,
                            max: r.max + 1,
                        }),
                        _ => None,
                    };
                    clear_cmp_if_written(&mut last_cmp, reg);
                }
                Instr::Dec { reg } => {
                    if cand[reg as usize]
                        && !matches!(ranges[reg as usize], Some(r) if r.min > i32::MIN)
                    {
                        cand[reg as usize] = false;
                    }
                    ranges[reg as usize] = match ranges[reg as usize] {
                        Some(r) if r.min > i32::MIN => Some(I32Range {
                            min: r.min - 1,
                            max: r.max - 1,
                        }),
                        _ => None,
                    };
                    clear_cmp_if_written(&mut last_cmp, reg);
                }
                Instr::Add { dst, lhs, rhs }
                | Instr::Sub { dst, lhs, rhs }
                | Instr::Mul { dst, lhs, rhs }
                | Instr::Div { dst, lhs, rhs }
                | Instr::StrictEq { dst, lhs, rhs }
                | Instr::StrictNe { dst, lhs, rhs } => {
                    check_read(lhs, &ranges, &mut cand);
                    check_read(rhs, &ranges, &mut cand);
                    ranges[dst as usize] = None;
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::AddIntImm { dst, lhs, .. }
                | Instr::SubIntImm { dst, lhs, .. }
                | Instr::Neg { dst, src: lhs }
                | Instr::Not { dst, src: lhs } => {
                    check_read(lhs, &ranges, &mut cand);
                    ranges[dst as usize] = None;
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::Lt { dst, lhs, rhs } => {
                    check_read(lhs, &ranges, &mut cand);
                    check_read(rhs, &ranges, &mut cand);
                    ranges[dst as usize] = None;
                    last_cmp = if dst != lhs && dst != rhs {
                        Some((PureF64CmpOp::Lt, dst, lhs, rhs))
                    } else {
                        None
                    };
                }
                Instr::Le { dst, lhs, rhs } => {
                    check_read(lhs, &ranges, &mut cand);
                    check_read(rhs, &ranges, &mut cand);
                    ranges[dst as usize] = None;
                    last_cmp = if dst != lhs && dst != rhs {
                        Some((PureF64CmpOp::Le, dst, lhs, rhs))
                    } else {
                        None
                    };
                }
                Instr::Gt { dst, lhs, rhs } => {
                    check_read(lhs, &ranges, &mut cand);
                    check_read(rhs, &ranges, &mut cand);
                    ranges[dst as usize] = None;
                    last_cmp = if dst != lhs && dst != rhs {
                        Some((PureF64CmpOp::Gt, dst, lhs, rhs))
                    } else {
                        None
                    };
                }
                Instr::Ge { dst, lhs, rhs } => {
                    check_read(lhs, &ranges, &mut cand);
                    check_read(rhs, &ranges, &mut cand);
                    ranges[dst as usize] = None;
                    last_cmp = if dst != lhs && dst != rhs {
                        Some((PureF64CmpOp::Ge, dst, lhs, rhs))
                    } else {
                        None
                    };
                }
                Instr::LoadTrue { dst } | Instr::LoadFalse { dst } => {
                    ranges[dst as usize] = None;
                    clear_cmp_if_written(&mut last_cmp, dst);
                }
                Instr::Jump { .. } => break,
                Instr::JumpIfFalse { cond, .. } => {
                    check_read(cond, &ranges, &mut cand);
                    if let Some((op, cmp_cond, lhs, rhs)) = last_cmp
                        && cmp_cond == cond
                        && !refine_opt_i32_cmp(&mut ranges, op, lhs, rhs)
                    {
                        break;
                    }
                }
                Instr::JumpIfTrue { cond, .. } => {
                    check_read(cond, &ranges, &mut cand);
                    if let Some((op, cmp_cond, lhs, rhs)) = last_cmp
                        && cmp_cond == cond
                        && !refine_opt_i32_cmp(&mut ranges, op.negate(), lhs, rhs)
                    {
                        break;
                    }
                }
                Instr::LtJumpFalse { lhs, rhs, .. } => {
                    check_read(lhs, &ranges, &mut cand);
                    check_read(rhs, &ranges, &mut cand);
                    if !refine_opt_i32_cmp(&mut ranges, PureF64CmpOp::Lt, lhs, rhs) {
                        break;
                    }
                }
                Instr::LeJumpFalse { lhs, rhs, .. } => {
                    check_read(lhs, &ranges, &mut cand);
                    check_read(rhs, &ranges, &mut cand);
                    if !refine_opt_i32_cmp(&mut ranges, PureF64CmpOp::Le, lhs, rhs) {
                        break;
                    }
                }
                Instr::LtIntImmJumpFalse { lhs, imm, .. } => {
                    check_read(lhs, &ranges, &mut cand);
                    if !refine_opt_i32_lt_imm(&mut ranges, lhs, imm) {
                        break;
                    }
                }
                Instr::Return { val } => {
                    check_read(val, &ranges, &mut cand);
                    break;
                }
                Instr::Nop => {}
                _ => unreachable!("excluded by analyze_pure_f64_body"),
            }
            pc += 1;
        }
    }

    for r in 0..num_regs {
        if !cand[r] {
            continue;
        }
        reg_uses_i32[r] = true;
        reg_uses_f64[r] = false;
        for state in entry_states.iter_mut().flatten() {
            if state[r] == PureF64RegTy::F64 {
                state[r] = PureF64RegTy::I32;
            }
        }
    }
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
                Instr::Move { dst, src } => match *state.get(src as usize)? {
                    PureF64RegTy::F64 => {
                        set_reg(&mut state, &mut reg_uses_f64, dst, PureF64RegTy::F64)?;
                    }
                    PureF64RegTy::Bool => {
                        set_reg(&mut state, &mut reg_uses_bool, dst, PureF64RegTy::Bool)?;
                    }
                    PureF64RegTy::Invalid | PureF64RegTy::I32 => return None,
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

    let mut reg_uses_i32 = vec![false; num_regs];
    promote_pure_f64_i32_counters(
        compiled,
        proto,
        &mut entry_states,
        &is_target,
        &mut reg_uses_f64,
        &mut reg_uses_i32,
        &reg_uses_bool,
    );

    Some(PureF64Plan {
        entry_states,
        is_target,
        reg_uses_f64,
        reg_uses_i32,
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

#[cfg(all(test, feature = "jit"))]
pub(crate) fn pure_f64_i32_reg_count(
    module: &CompiledModule,
    proto_id: u32,
    proto: &FunctionProto,
) -> usize {
    if !is_native_eligible(module, proto) || is_pure_int_body(proto_id, proto) {
        return 0;
    }
    analyze_pure_f64_body(module, proto_id, proto)
        .map(|plan| plan.reg_uses_i32.iter().filter(|&&b| b).count())
        .unwrap_or(0)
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum I32LoopCmp {
    Lt(u16),
    Le(u16),
    LtImm(i16),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum I32LoopStep {
    Const(i32),
    Reg(u16),
}

struct GuardedI32Loop {
    hdr_pc: usize,
    exit_pc: usize,
    iv_reg: u16,
    cmp: I32LoopCmp,
    step: I32LoopStep,
    /// Bitmask of local array slots (`1u8 << slot`) that have no `push` inside
    /// `(hdr_pc, exit_pc)` and are indexed by `iv_reg` (or an alias) before the
    /// induction variable update.
    guarded_arr_mask: u8,
    /// Loop-invariant bitmask of local array slots already guarded by an
    /// enclosing guarded loop with a matching or tighter limit on the same slot.
    inherited_arr_mask: u8,
    /// Secondary counters `(inc_pc, reg)` modified only by a single non-looping
    /// `Inc { reg }` in `(hdr_pc, exit_pc)`.
    guarded_inc_pcs: Vec<(usize, u16)>,
    /// Registers written anywhere inside `(hdr_pc, exit_pc)`.
    written_regs: Vec<bool>,
}

struct I32ArrayPlan {
    entry_states: Vec<Option<Vec<I32ArrRegTy>>>,
    is_target: Vec<bool>,
    reg_uses_i32: Vec<bool>,
    reg_uses_bool: Vec<bool>,
    elem_kinds: [LocalElemKind; MAX_LOCAL_ARRAYS],
    num_arrays: usize,
    has_push: bool,
    guarded_loops: Vec<GuardedI32Loop>,
    hdr_to_loop: Vec<Option<usize>>,
    update_to_loop: Vec<Option<usize>>,
    acc_inc_pcs: Vec<bool>,
    unchecked_elem_pcs: Vec<bool>,
}

#[inline]
fn i32_array_written_reg(instr: Instr) -> Option<u16> {
    match instr {
        Instr::LoadInt { dst, .. }
        | Instr::LoadConst { dst, .. }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst }
        | Instr::NewArray { dst, .. }
        | Instr::Move { dst, .. }
        | Instr::Add { dst, .. }
        | Instr::Sub { dst, .. }
        | Instr::Mul { dst, .. }
        | Instr::Rem { dst, .. }
        | Instr::BitAnd { dst, .. }
        | Instr::BitOr { dst, .. }
        | Instr::BitXor { dst, .. }
        | Instr::Shl { dst, .. }
        | Instr::Shr { dst, .. }
        | Instr::AddIntImm { dst, .. }
        | Instr::SubIntImm { dst, .. }
        | Instr::Neg { dst, .. }
        | Instr::BitNot { dst, .. }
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
        _ => None,
    }
}

struct GuardedI32LoopPlan {
    guarded_loops: Vec<GuardedI32Loop>,
    hdr_to_loop: Vec<Option<usize>>,
    update_to_loop: Vec<Option<usize>>,
    acc_inc_pcs: Vec<bool>,
    unchecked_elem_pcs: Vec<bool>,
}

/// Detects single-entry counting loops in a validated `i32` + local-array
/// function whose induction variable update and read-only-length array
/// accesses can be protected by a single entry guard emitted after the initial
/// header check passes.
fn detect_guarded_i32_loops(
    proto: &FunctionProto,
    entry_states: &[Option<Vec<I32ArrRegTy>>],
    is_target: &[bool],
    pc_arr_slot: &[u8],
) -> GuardedI32LoopPlan {
    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;
    let mut guarded_loops: Vec<GuardedI32Loop> = Vec::new();
    let mut hdr_to_loop: Vec<Option<usize>> = vec![None; code_len];
    let mut update_to_loop: Vec<Option<usize>> = vec![None; code_len];
    let mut acc_inc_pcs: Vec<bool> = vec![false; code_len];
    let mut unchecked_elem_pcs: Vec<bool> = vec![false; code_len];
    let mut write_counts = vec![0u32; num_regs];
    let mut single_inc_pc = vec![usize::MAX; num_regs];
    let mut is_iv_alias = vec![false; num_regs];
    let mut elem_pcs_for_loop: Vec<usize> = Vec::new();

    for hdr_pc in 0..code_len {
        let Some(ref hdr_state) = entry_states[hdr_pc] else {
            continue;
        };
        if !is_target[hdr_pc] {
            continue;
        }
        let (iv_reg, cmp, exit_pc) = match proto.code[hdr_pc] {
            Instr::LtJumpFalse { lhs, rhs, target } => (lhs, I32LoopCmp::Lt(rhs), target as usize),
            Instr::LeJumpFalse { lhs, rhs, target } => (lhs, I32LoopCmp::Le(rhs), target as usize),
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                (lhs, I32LoopCmp::LtImm(imm), target as usize)
            }
            _ => continue,
        };
        if exit_pc <= hdr_pc + 1 || exit_pc >= code_len || is_target[hdr_pc + 1] {
            continue;
        }
        let limit_reg = match cmp {
            I32LoopCmp::Lt(r) | I32LoopCmp::Le(r) => {
                if r == iv_reg {
                    continue;
                }
                Some(r)
            }
            I32LoopCmp::LtImm(_) => None,
        };

        // Ensure proper nesting with previously accepted loops.
        let mut properly_nested = true;
        for prev in &guarded_loops {
            let disjoint = exit_pc <= prev.hdr_pc || hdr_pc >= prev.exit_pc;
            let inside_prev = hdr_pc > prev.hdr_pc && exit_pc <= prev.exit_pc;
            if !disjoint && !inside_prev {
                properly_nested = false;
                break;
            }
        }
        if !properly_nested {
            continue;
        }

        // Verify single-entry loop and presence of at least one backedge to `hdr_pc`.
        let mut has_backedge = false;
        let mut single_entry = true;
        for (pc, &instr) in proto.code.iter().enumerate() {
            let Some(t) = instr_jump_target(instr) else {
                continue;
            };
            let t = t as usize;
            if pc > hdr_pc && pc < exit_pc {
                if t == hdr_pc {
                    has_backedge = true;
                }
            } else if t > hdr_pc && t < exit_pc {
                single_entry = false;
                break;
            }
        }
        if !has_backedge || !single_entry {
            continue;
        }

        // Scan `(hdr_pc, exit_pc)` for writes to `iv_reg`, `limit_reg`, and other regs.
        let mut written_regs = vec![false; num_regs];
        write_counts.fill(0);
        single_inc_pc.fill(usize::MAX);
        // `(arith_pc, write_pc, step)`: for direct updates `arith_pc == write_pc`;
        // for `Add { dst: tmp, lhs: iv, rhs: step }; Move { dst: iv, src: tmp }`,
        // `arith_pc == write_pc - 1`.
        let mut iv_update: Option<(usize, usize, I32LoopStep)> = None;
        let mut iv_ok = true;
        let mut pushed_arr_mask: u8 = 0;

        for pc in (hdr_pc + 1)..exit_pc {
            let instr = proto.code[pc];
            if let Instr::CallMethod { .. } = instr {
                let slot = pc_arr_slot[pc];
                if (slot as usize) < MAX_LOCAL_ARRAYS {
                    pushed_arr_mask |= 1u8 << slot;
                } else {
                    pushed_arr_mask = u8::MAX;
                }
            }
            if let Some(dst) = i32_array_written_reg(instr) {
                let idx = dst as usize;
                written_regs[idx] = true;
                write_counts[idx] = write_counts[idx].saturating_add(1);
                if matches!(instr, Instr::Inc { reg } if reg == dst) {
                    single_inc_pc[idx] = pc;
                }
                if dst == iv_reg {
                    if iv_update.is_some() {
                        iv_ok = false;
                        break;
                    }
                    let parsed = match instr {
                        Instr::Inc { reg } if reg == iv_reg => Some((pc, I32LoopStep::Const(1))),
                        Instr::AddIntImm { dst, lhs, imm }
                            if dst == iv_reg && lhs == iv_reg && imm > 0 =>
                        {
                            Some((pc, I32LoopStep::Const(i32::from(imm))))
                        }
                        Instr::Add { dst, lhs, rhs }
                            if dst == iv_reg && lhs == iv_reg && rhs != iv_reg =>
                        {
                            Some((pc, I32LoopStep::Reg(rhs)))
                        }
                        Instr::Add { dst, lhs, rhs }
                            if dst == iv_reg && rhs == iv_reg && lhs != iv_reg =>
                        {
                            Some((pc, I32LoopStep::Reg(lhs)))
                        }
                        Instr::Move { dst, src: tmp }
                            if dst == iv_reg
                                && tmp != iv_reg
                                && pc > hdr_pc + 1
                                && !is_target[pc] =>
                        {
                            match proto.code[pc - 1] {
                                Instr::AddIntImm {
                                    dst: t, lhs, imm, ..
                                } if t == tmp && lhs == iv_reg && imm > 0 => {
                                    Some((pc - 1, I32LoopStep::Const(i32::from(imm))))
                                }
                                Instr::Add { dst: t, lhs, rhs }
                                    if t == tmp && lhs == iv_reg && rhs != iv_reg =>
                                {
                                    Some((pc - 1, I32LoopStep::Reg(rhs)))
                                }
                                Instr::Add { dst: t, lhs, rhs }
                                    if t == tmp && rhs == iv_reg && lhs != iv_reg =>
                                {
                                    Some((pc - 1, I32LoopStep::Reg(lhs)))
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    match parsed {
                        Some((arith_pc, s)) => iv_update = Some((arith_pc, pc, s)),
                        None => {
                            iv_ok = false;
                            break;
                        }
                    }
                }
            }
        }
        if !iv_ok {
            continue;
        }
        let Some((arith_pc, write_pc, step)) = iv_update else {
            continue;
        };
        if let Some(lim) = limit_reg
            && written_regs[lim as usize]
        {
            continue;
        }
        let step_reg = match step {
            I32LoopStep::Reg(r) => {
                if written_regs[r as usize] || hdr_state[r as usize] != I32ArrRegTy::I32 {
                    continue;
                }
                Some(r)
            }
            I32LoopStep::Const(k) => {
                // Reject `LtImm(imm)` with constant step that can overflow statically.
                if let I32LoopCmp::LtImm(imm) = cmp
                    && i64::from(i32::from(imm) - 1) + i64::from(k) > i64::from(i32::MAX)
                {
                    continue;
                }
                None
            }
        };

        // Ensure nothing in `(arith_pc, exit_pc)` jumps back into `(hdr_pc, write_pc]`,
        // so the induction-variable update executes at most once per header check
        // and every PC in `(hdr_pc, write_pc)` sees the pre-update `iv_reg` value.
        let mut update_is_tail = true;
        for &instr in &proto.code[(arith_pc + 1)..exit_pc] {
            if let Some(t) = instr_jump_target(instr) {
                let t = t as usize;
                if t > hdr_pc && t <= write_pc {
                    update_is_tail = false;
                    break;
                }
            }
        }
        if !update_is_tail {
            continue;
        }

        // Identify local arrays indexed by `iv_reg` (or a basic-block `Move`
        // alias of `iv_reg`) in `(hdr_pc, write_pc)` that never grow inside
        // `(hdr_pc, exit_pc)`.
        let allow_non_neg_guards = !matches!(cmp, I32LoopCmp::LtImm(imm) if imm <= 0);
        let mut guarded_arr_mask: u8 = 0;
        elem_pcs_for_loop.clear();
        if allow_non_neg_guards {
            is_iv_alias.fill(false);
            is_iv_alias[iv_reg as usize] = true;
            for pc in (hdr_pc + 1)..write_pc {
                if is_target[pc] {
                    is_iv_alias.fill(false);
                    is_iv_alias[iv_reg as usize] = true;
                }
                let instr = proto.code[pc];
                match instr {
                    Instr::GetElem { key, .. } | Instr::SetElem { key, .. }
                        if is_iv_alias[key as usize] =>
                    {
                        let slot = pc_arr_slot[pc];
                        if (slot as usize) < MAX_LOCAL_ARRAYS {
                            let bit = 1u8 << slot;
                            if (pushed_arr_mask & bit) == 0 {
                                guarded_arr_mask |= bit;
                                elem_pcs_for_loop.push(pc);
                            }
                        }
                    }
                    _ => {}
                }
                match instr {
                    Instr::Move { dst, src } => {
                        is_iv_alias[dst as usize] = is_iv_alias[src as usize];
                    }
                    _ => {
                        if let Some(dst) = i32_array_written_reg(instr) {
                            is_iv_alias[dst as usize] = false;
                        }
                    }
                }
            }
        }

        // Identify secondary counters incremented at most once per loop iteration.
        let mut guarded_inc_pcs: Vec<(usize, u16)> = Vec::new();
        if allow_non_neg_guards {
            for r in 0..num_regs {
                let reg = r as u16;
                if reg == iv_reg
                    || Some(reg) == limit_reg
                    || Some(reg) == step_reg
                    || hdr_state[r] != I32ArrRegTy::I32
                    || write_counts[r] != 1
                    || single_inc_pc[r] == usize::MAX
                {
                    continue;
                }
                let inc_pc = single_inc_pc[r];
                if acc_inc_pcs[inc_pc] {
                    continue;
                }
                // Verify `inc_pc` cannot be re-entered without going through `hdr_pc`.
                let mut at_most_once = true;
                for &instr in &proto.code[inc_pc..exit_pc] {
                    if let Some(t) = instr_jump_target(instr) {
                        let t = t as usize;
                        if t > hdr_pc && t <= inc_pc {
                            at_most_once = false;
                            break;
                        }
                    }
                }
                if at_most_once {
                    guarded_inc_pcs.push((inc_pc, reg));
                }
            }
        }

        // Check if any enclosing guarded loop already guarantees the array length
        // bound for the same slot and a matching or tighter limit.
        let mut inherited_arr_mask: u8 = 0;
        if guarded_arr_mask != 0 {
            for prev in &guarded_loops {
                if !(hdr_pc > prev.hdr_pc && exit_pc <= prev.exit_pc) {
                    continue;
                }
                let limit_covered = match (prev.cmp, cmp) {
                    (a, b) if a == b => true,
                    (I32LoopCmp::Le(r1), I32LoopCmp::Lt(r2)) if r1 == r2 => true,
                    (I32LoopCmp::LtImm(i1), I32LoopCmp::LtImm(i2)) if i1 >= i2 => true,
                    _ => false,
                };
                if limit_covered {
                    inherited_arr_mask |= guarded_arr_mask & prev.guarded_arr_mask;
                }
            }
        }

        let loop_idx = guarded_loops.len();
        hdr_to_loop[hdr_pc] = Some(loop_idx);
        update_to_loop[arith_pc] = Some(loop_idx);
        for &(inc_pc, _) in &guarded_inc_pcs {
            acc_inc_pcs[inc_pc] = true;
        }
        for &pc in &elem_pcs_for_loop {
            unchecked_elem_pcs[pc] = true;
        }

        guarded_loops.push(GuardedI32Loop {
            hdr_pc,
            exit_pc,
            iv_reg,
            cmp,
            step,
            guarded_arr_mask,
            inherited_arr_mask,
            guarded_inc_pcs,
            written_regs,
        });
    }

    GuardedI32LoopPlan {
        guarded_loops,
        hdr_to_loop,
        update_to_loop,
        acc_inc_pcs,
        unchecked_elem_pcs,
    }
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
        || arity == 0
        || code_len == 0
        || num_regs < arity
        || proto_uses_floats(compiled, proto)
    {
        return None;
    }

    let mut is_target = vec![false; code_len];
    is_target[0] = true;
    let mut min_backedge_target = usize::MAX;
    let mut new_array_slot: Vec<Option<u8>> = vec![None; code_len];
    let mut new_array_pcs = [0usize; MAX_LOCAL_ARRAYS];
    let mut num_arrays = 0usize;

    for (pc, &instr) in proto.code.iter().enumerate() {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            if t >= code_len {
                return None;
            }
            is_target[t] = true;
            if t <= pc {
                min_backedge_target = min_backedge_target.min(t);
            }
        }
        if let Instr::NewArray { count, .. } = instr {
            if count != 0 || num_arrays >= MAX_LOCAL_ARRAYS {
                return None;
            }
            new_array_slot[pc] = Some(num_arrays as u8);
            new_array_pcs[num_arrays] = pc;
            num_arrays += 1;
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

    let mut entry_states: Vec<Option<Vec<I32ArrRegTy>>> = vec![None; code_len];
    let mut pc_arr_slot: Vec<u8> = vec![u8::MAX; code_len];
    let mut init_state = vec![I32ArrRegTy::Invalid; num_regs];
    let mut reg_uses_i32 = vec![false; num_regs];
    let mut reg_uses_bool = vec![false; num_regs];
    let mut elem_kinds = [LocalElemKind::Unknown; MAX_LOCAL_ARRAYS];
    let mut has_push = false;

    for r in 0..arity {
        init_state[r] = I32ArrRegTy::I32;
        reg_uses_i32[r] = true;
    }
    entry_states[0] = Some(init_state);
    let mut worklist = vec![0usize];

    let merge_into = |target_pc: usize,
                      state: &[I32ArrRegTy],
                      entry_states: &mut [Option<Vec<I32ArrRegTy>>],
                      worklist: &mut Vec<usize>| {
        match &mut entry_states[target_pc] {
            None => {
                entry_states[target_pc] = Some(state.to_vec());
                worklist.push(target_pc);
            }
            Some(existing) => {
                let mut changed = false;
                for (dst, &src) in existing.iter_mut().zip(state.iter()) {
                    if *dst != src && *dst != I32ArrRegTy::Invalid {
                        *dst = I32ArrRegTy::Invalid;
                        changed = true;
                    }
                }
                if changed {
                    worklist.push(target_pc);
                }
            }
        }
    };

    let set_i32 = |state: &mut [I32ArrRegTy], uses: &mut [bool], dst: u16| -> Option<()> {
        let idx = dst as usize;
        *state.get_mut(idx)? = I32ArrRegTy::I32;
        uses[idx] = true;
        Some(())
    };
    let set_bool = |state: &mut [I32ArrRegTy], uses: &mut [bool], dst: u16| -> Option<()> {
        let idx = dst as usize;
        *state.get_mut(idx)? = I32ArrRegTy::Bool;
        uses[idx] = true;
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

    while let Some(start_pc) = worklist.pop() {
        let mut state = entry_states[start_pc].clone().unwrap();
        let mut pc = start_pc;
        loop {
            if pc >= code_len {
                return None;
            }
            if pc > start_pc && is_target[pc] {
                merge_into(pc, &state, &mut entry_states, &mut worklist);
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { dst, .. } => {
                    set_i32(&mut state, &mut reg_uses_i32, dst)?;
                }
                Instr::LoadConst { dst, idx } => match compiled.constants.get(idx as usize)? {
                    ConstValue::Int(_) => set_i32(&mut state, &mut reg_uses_i32, dst)?,
                    ConstValue::Bool(_) => set_bool(&mut state, &mut reg_uses_bool, dst)?,
                    _ => return None,
                },
                Instr::LoadTrue { dst } | Instr::LoadFalse { dst } => {
                    set_bool(&mut state, &mut reg_uses_bool, dst)?;
                }
                Instr::NewArray { dst, count: 0, .. } => {
                    let slot = new_array_slot[pc]?;
                    *state.get_mut(dst as usize)? = I32ArrRegTy::LocalArr(slot);
                }
                Instr::Move { dst, src } => match *state.get(src as usize)? {
                    I32ArrRegTy::I32 => set_i32(&mut state, &mut reg_uses_i32, dst)?,
                    I32ArrRegTy::Bool => set_bool(&mut state, &mut reg_uses_bool, dst)?,
                    I32ArrRegTy::LocalArr(slot) => {
                        *state.get_mut(dst as usize)? = I32ArrRegTy::LocalArr(slot);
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
                    set_i32(&mut state, &mut reg_uses_i32, dst)?;
                }
                Instr::AddIntImm { dst, lhs, .. }
                | Instr::SubIntImm { dst, lhs, .. }
                | Instr::Neg { dst, src: lhs }
                | Instr::BitNot { dst, src: lhs } => {
                    if *state.get(lhs as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    set_i32(&mut state, &mut reg_uses_i32, dst)?;
                }
                Instr::Inc { reg } | Instr::Dec { reg } => {
                    if *state.get(reg as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    set_i32(&mut state, &mut reg_uses_i32, reg)?;
                }
                Instr::Not { dst, src } => match *state.get(src as usize)? {
                    I32ArrRegTy::Bool | I32ArrRegTy::I32 => {
                        set_bool(&mut state, &mut reg_uses_bool, dst)?;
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
                    set_bool(&mut state, &mut reg_uses_bool, dst)?;
                }
                Instr::StrictEq { dst, lhs, rhs } | Instr::StrictNe { dst, lhs, rhs } => {
                    match (*state.get(lhs as usize)?, *state.get(rhs as usize)?) {
                        (I32ArrRegTy::I32, I32ArrRegTy::I32)
                        | (I32ArrRegTy::Bool, I32ArrRegTy::Bool) => {
                            set_bool(&mut state, &mut reg_uses_bool, dst)?;
                        }
                        _ => return None,
                    }
                }
                Instr::GetProp { dst, obj, key, .. } => {
                    if compiled.strings.get(key as usize).map(String::as_str) != Some("length") {
                        return None;
                    }
                    if !matches!(*state.get(obj as usize)?, I32ArrRegTy::LocalArr(_)) {
                        return None;
                    }
                    set_i32(&mut state, &mut reg_uses_i32, dst)?;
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
                    pc_arr_slot[pc] = slot;
                    let val_ty = *state.get(args_start as usize)?;
                    unify_elem(&mut elem_kinds, slot as usize, val_ty)?;
                    has_push = true;
                    set_i32(&mut state, &mut reg_uses_i32, dst)?;
                }
                Instr::GetElem { dst, obj, key } => {
                    let I32ArrRegTy::LocalArr(slot) = *state.get(obj as usize)? else {
                        return None;
                    };
                    pc_arr_slot[pc] = slot;
                    if *state.get(key as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    match elem_kinds[slot as usize] {
                        LocalElemKind::Bool => set_bool(&mut state, &mut reg_uses_bool, dst)?,
                        LocalElemKind::I32 => set_i32(&mut state, &mut reg_uses_i32, dst)?,
                        LocalElemKind::Unknown => return None,
                    }
                }
                Instr::SetElem { obj, key, val } => {
                    let I32ArrRegTy::LocalArr(slot) = *state.get(obj as usize)? else {
                        return None;
                    };
                    pc_arr_slot[pc] = slot;
                    if *state.get(key as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    let val_ty = *state.get(val as usize)?;
                    unify_elem(&mut elem_kinds, slot as usize, val_ty)?;
                }
                Instr::Jump { target } => {
                    merge_into(target as usize, &state, &mut entry_states, &mut worklist);
                    break;
                }
                Instr::JumpIfFalse { cond, target } | Instr::JumpIfTrue { cond, target } => {
                    if !matches!(
                        *state.get(cond as usize)?,
                        I32ArrRegTy::Bool | I32ArrRegTy::I32
                    ) {
                        return None;
                    }
                    merge_into(target as usize, &state, &mut entry_states, &mut worklist);
                }
                Instr::LtJumpFalse { lhs, rhs, target }
                | Instr::LeJumpFalse { lhs, rhs, target } => {
                    if *state.get(lhs as usize)? != I32ArrRegTy::I32
                        || *state.get(rhs as usize)? != I32ArrRegTy::I32
                    {
                        return None;
                    }
                    merge_into(target as usize, &state, &mut entry_states, &mut worklist);
                }
                Instr::LtIntImmJumpFalse { lhs, target, .. } => {
                    if *state.get(lhs as usize)? != I32ArrRegTy::I32 {
                        return None;
                    }
                    merge_into(target as usize, &state, &mut entry_states, &mut worklist);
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

    let GuardedI32LoopPlan {
        guarded_loops,
        hdr_to_loop,
        update_to_loop,
        acc_inc_pcs,
        unchecked_elem_pcs,
    } = detect_guarded_i32_loops(proto, &entry_states, &is_target, &pc_arr_slot);

    Some(I32ArrayPlan {
        entry_states,
        is_target,
        reg_uses_i32,
        reg_uses_bool,
        elem_kinds,
        num_arrays,
        has_push,
        guarded_loops,
        hdr_to_loop,
        update_to_loop,
        acc_inc_pcs,
        unchecked_elem_pcs,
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

#[cfg(all(test, feature = "jit"))]
pub(crate) fn i32_array_guarded_stats(
    module: &CompiledModule,
    proto_id: u32,
    proto: &FunctionProto,
) -> (usize, usize) {
    if !is_native_eligible(module, proto) || is_pure_int_body(proto_id, proto) {
        return (0, 0);
    }
    analyze_i32_array_body(module, proto_id, proto)
        .map(|plan| {
            let unchecked_elems = plan.unchecked_elem_pcs.iter().filter(|&&b| b).count();
            (plan.guarded_loops.len(), unchecked_elems)
        })
        .unwrap_or((0, 0))
}

#[derive(Clone, Copy)]
enum CompileProfile {
    /// Full optimization (`opt_level = speed`, Ion register allocator).
    Speed,
    /// Skips mid-end e-graph optimization (`opt_level = none`) while keeping
    /// Ion register allocation for compact register usage across calls.
    NoOptIon,
    /// Fast compilation (`opt_level = none`, single-pass register allocator)
    /// for cold one-shot entry scripts and thin twin wrappers.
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
            if pc == 0 || pc_blocks.get(pc).is_some_and(Option::is_some) {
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
                Some(ConstValue::Str(_)) => KnownVal::String,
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
        | Instr::NewObject { dst, .. }
        | Instr::GetProp { dst, .. }
        | Instr::GetElem { dst, .. }
        | Instr::MakeClosure { dst, .. }
        | Instr::DeleteElem { dst, .. }
        | Instr::CallKnown { dst, .. }
        | Instr::Call { dst, .. }
        | Instr::CallMethod { dst, .. }
        | Instr::CallSpread { dst, .. }
        | Instr::Construct { dst, .. } => set(state, dst, KnownVal::Any),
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
        | Instr::InstanceOf { dst, .. } => set(state, dst, KnownVal::OtherPrim),
        Instr::SetGlobal { .. }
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
        | Instr::Return { .. }
        | Instr::Throw { .. }
        | Instr::Nop => {}
        _ => state.fill(KnownVal::Any),
    }
}

/// Returns `true` if `instr` can invoke user JavaScript (and thus trigger GC)
/// given the static [`KnownVal`] state at the instruction.
#[inline]
fn instr_may_run_js_with_known(instr: Instr, known: &KnownValScratch) -> bool {
    if !may_run_js(instr) {
        return false;
    }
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
        | Instr::Ushr { lhs, rhs, .. } => {
            !(known.get(lhs).is_non_object_prim() && known.get(rhs).is_non_object_prim())
        }
        Instr::AddIntImm { lhs: src, .. }
        | Instr::SubIntImm { lhs: src, .. }
        | Instr::Neg { src, .. }
        | Instr::BitNot { src, .. }
        | Instr::ToNumber { src, .. }
        | Instr::ToString { src, .. } => !known.get(src).is_non_object_prim(),
        Instr::Inc { reg } | Instr::Dec { reg } => !known.get(reg).is_non_object_prim(),
        _ => true,
    }
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum Helper {
    Add,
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
    ToString,
    ToBoolean,
    TypeOf,
    StrictEq,
    Eq,
    Lt,
    Le,
    In,
    InstanceOf,
    GetGlobal,
    SetGlobal,
    NewObject,
    NewArray,
    ArrayPush,
    LocalBufGrow,
    LocalBufFree,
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
    SetProto,
    DefineAccessor,
    MakeClosure,
    Call,
    CallMethod,
    CallKnown,
    CallSpread,
    Construct,
    Throw,
    GcSafepoint,
}

const HELPER_COUNT: usize = 53;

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
            Helper::ToString => ("sje_rt_to_string", &[ptr_ty, i64t], Some(i64t)),
            Helper::ToBoolean => ("sje_rt_to_boolean", &[ptr_ty, i64t], Some(i64t)),
            Helper::TypeOf => ("sje_rt_typeof", &[ptr_ty, i64t], Some(i64t)),
            Helper::StrictEq => ("sje_rt_strict_eq", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Eq => ("sje_rt_eq", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Lt => ("sje_rt_lt", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::Le => ("sje_rt_le", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::In => ("sje_rt_in", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::InstanceOf => ("sje_rt_instanceof", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::GetGlobal => ("sje_rt_get_global", &[ptr_ty, i32t], Some(i64t)),
            Helper::SetGlobal => ("sje_rt_set_global", &[ptr_ty, i32t, i64t], None),
            Helper::NewObject => ("sje_rt_new_object", &[ptr_ty, i32t], Some(i64t)),
            Helper::NewArray => ("sje_rt_new_array", &[ptr_ty, ptr_ty, i32t], Some(i64t)),
            Helper::ArrayPush => ("sje_rt_array_push", &[ptr_ty, i64t, i64t], None),
            Helper::LocalBufGrow => ("sje_rt_local_buf_grow", &[ptr_ty, i32t], Some(i64t)),
            Helper::LocalBufFree => ("sje_rt_local_buf_free", &[ptr_ty, ptr_ty, i32t], None),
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
            Helper::SetElem => ("sje_rt_set_elem", &[ptr_ty, i64t, i64t, i64t], Some(i64t)),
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
            Helper::DeleteElem => ("sje_rt_delete_elem", &[ptr_ty, i64t, i64t], Some(i64t)),
            Helper::ObjectKeys => ("sje_rt_object_keys", &[ptr_ty, i64t], Some(i64t)),
            Helper::SetProto => ("sje_rt_set_proto", &[ptr_ty, i64t, i64t], None),
            Helper::DefineAccessor => (
                "sje_rt_define_accessor",
                &[ptr_ty, i64t, i64t, i64t, i32t],
                None,
            ),
            Helper::MakeClosure => ("sje_rt_make_closure", &[ptr_ty, i32t, i64t], Some(i64t)),
            Helper::Call => ("sje_rt_call", &[ptr_ty, i64t, ptr_ty, i32t], Some(i64t)),
            Helper::CallMethod => (
                "sje_rt_call_method",
                &[ptr_ty, i64t, i32t, ptr_ty, i32t, i32t, i32t],
                Some(i64t),
            ),
            Helper::CallKnown => (
                "sje_rt_call_known",
                &[ptr_ty, i32t, ptr_ty, i32t],
                Some(i64t),
            ),
            Helper::CallSpread => (
                "sje_rt_call_spread",
                &[ptr_ty, i64t, i64t, i64t],
                Some(i64t),
            ),
            Helper::Construct => (
                "sje_rt_construct",
                &[ptr_ty, i64t, ptr_ty, i32t],
                Some(i64t),
            ),
            Helper::Throw => ("sje_rt_throw", &[ptr_ty, i64t], Some(i64t)),
            Helper::GcSafepoint => ("sje_rt_gc_safepoint", &[ptr_ty], None),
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
}

/// Reusable per-thread Cranelift and lowering scratch buffers.
struct CompilerScratch {
    ctx: Context,
    fb_ctx: FunctionBuilderContext,
    liveness: LivenessScratch,
    known_vals: KnownValScratch,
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
        scratch.i32_live_in.clear();
        scratch.i32_target_slot.clear();
        scratch.i32_has_backedge.clear();
        scratch.i32_entry_consts.clear();
        scratch.i32_block_bounds.clear();
        scratch.i32_block_init.clear();
        scratch.i32_cur_bounds.clear();
        scratch.i32_taken_bounds.clear();
        let _ = COMPILER_SCRATCH.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut()
                && slot.is_none()
            {
                *slot = Some(scratch);
            }
        });
    }
}

/// Compiles all eligible functions of `compiled` into the Cranelift `Module`
/// (either a `JITModule` or an `ObjectModule`). Returns `Vec<Option<ClFuncId>>`
/// indexed by `proto_id`.
pub fn compile_to_cranelift<M: Module>(
    compiled: &CompiledModule,
    cl_module: &mut M,
) -> Result<Vec<Option<ClFuncId>>, String> {
    compile_to_cranelift_inner(compiled, &mut ModuleBridge(cl_module))
}

fn compile_to_cranelift_inner(
    compiled: &CompiledModule,
    cl_module: &mut dyn ClModule,
) -> Result<Vec<Option<ClFuncId>>, String> {
    let ptr_ty = cl_module.target_config().pointer_type();
    let mut helpers = HelperTable::new(cl_module, ptr_ty);
    let mut fast_isa = None;
    let mut noopt_ion_isa = None;

    // Pass 1: Declare every eligible function AND its optional unboxed twin.
    let mut fn_ids: Vec<Option<ClFuncId>> = vec![None; compiled.functions.len()];
    let mut i32_fn_ids: Vec<Option<ClFuncId>> = vec![None; compiled.functions.len()];
    let mut f64_twins: Vec<Option<(ClFuncId, PureF64Plan)>> =
        (0..compiled.functions.len()).map(|_| None).collect();
    let mut i32_array_twins: Vec<Option<(ClFuncId, I32ArrayPlan)>> = Vec::new();
    let mut sig = cl_module.make_signature();
    let mut any_eligible = false;

    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        if !is_native_eligible(compiled, proto) {
            continue;
        }
        any_eligible = true;
        cl_module.clear_signature(&mut sig);
        sig.params.push(AbiParam::new(ptr_ty)); // ctx
        sig.params.push(AbiParam::new(types::I64)); // this_val
        for _ in 0..proto.arity {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));

        let fid = if proto_id == 0 {
            cl_module.declare_function("sje_fn_0", Linkage::Export, &sig)?
        } else {
            cl_module.declare_anonymous_function(&sig)?
        };
        fn_ids[proto_id] = Some(fid);

        if is_pure_int_body(proto_id as u32, proto) {
            cl_module.clear_signature(&mut sig);
            for _ in 0..proto.arity {
                sig.params.push(AbiParam::new(types::I32));
            }
            sig.returns.push(AbiParam::new(types::I64));
            let ifid = cl_module.declare_anonymous_function(&sig)?;
            i32_fn_ids[proto_id] = Some(ifid);
        } else if let Some(plan) = analyze_pure_f64_body(compiled, proto_id as u32, proto) {
            cl_module.clear_signature(&mut sig);
            for _ in 0..proto.arity {
                sig.params.push(AbiParam::new(types::F64));
            }
            sig.returns.push(AbiParam::new(types::F64));
            let ffid = cl_module.declare_anonymous_function(&sig)?;
            f64_twins[proto_id] = Some((ffid, plan));
        } else if let Some(plan) = analyze_i32_array_body(compiled, proto_id as u32, proto) {
            cl_module.clear_signature(&mut sig);
            for _ in 0..proto.arity {
                sig.params.push(AbiParam::new(types::I32));
            }
            sig.returns.push(AbiParam::new(types::I64));
            let afid = cl_module
                .declare_anonymous_function(&sig)
                .map_err(|e| e.to_string())?;
            if i32_array_twins.is_empty() {
                i32_array_twins.resize_with(compiled.functions.len(), || None);
            }
            i32_array_twins[proto_id] = Some((afid, plan));
        }
    }

    if !any_eligible {
        return Ok(fn_ids);
    }

    let mut guard = CompilerScratchGuard::take();

    // Pass 2a: Define unboxed `i32` twin functions.
    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        let Some(cl_ifid) = i32_fn_ids[proto_id] else {
            continue;
        };
        guard.fb_ctx_clean = false;
        let use_fast_compile = {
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
                    &mut scratch.ctx,
                    &mut scratch.fb_ctx,
                    ptr_ty,
                )?;
            }
            guard.fb_ctx_clean = true;
            cl_module
                .define_function(cl_afid, &mut guard.get_mut().ctx)
                .map_err(|e| {
                    format!("Cranelift i32-array codegen failed for fn {proto_id}: {e:?}")
                })?;
        }
    }

    // Pass 2d: Define standard NaN-boxed functions (with fast prologue to twin if present).
    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        let Some(cl_fid) = fn_ids[proto_id] else {
            continue;
        };
        guard.fb_ctx_clean = false;
        let use_fast_compile = {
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
            scratch
                .ctx
                .func
                .signature
                .returns
                .push(AbiParam::new(types::I64));

            let one_shot_entry = proto_id == 0 && !has_backward_jump(proto);
            if let Some(cl_ifid) = i32_fn_ids[proto_id]
                && has_loop_or_self_call(proto_id as u32, proto)
            {
                lower_pure_i32_wrapper(
                    proto_id as u32,
                    proto,
                    cl_ifid,
                    &mut helpers,
                    cl_module,
                    &mut scratch.ctx,
                    &mut scratch.fb_ctx,
                    ptr_ty,
                )?;
                true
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
                true
            } else if let Some((cl_afid, _)) =
                i32_array_twins.get(proto_id).and_then(Option::as_ref)
            {
                lower_pure_i32_wrapper(
                    proto_id as u32,
                    proto,
                    *cl_afid,
                    &mut helpers,
                    cl_module,
                    &mut scratch.ctx,
                    &mut scratch.fb_ctx,
                    ptr_ty,
                )?;
                true
            } else {
                lower_function(
                    compiled,
                    proto_id as u32,
                    proto,
                    &fn_ids,
                    i32_fn_ids[proto_id],
                    one_shot_entry,
                    &mut helpers,
                    cl_module,
                    scratch,
                    ptr_ty,
                )?;
                one_shot_entry
            }
        };
        guard.fb_ctx_clean = true;

        if use_fast_compile {
            define_function_with_profile(
                cl_module,
                cl_fid,
                guard.get_mut(),
                &mut fast_isa,
                CompileProfile::Fast,
            )
            .map_err(|e| format!("Cranelift codegen failed for fn {proto_id}: {e}"))?;
        } else {
            cl_module
                .define_function(cl_fid, &mut guard.get_mut().ctx)
                .map_err(|e| format!("Cranelift codegen failed for fn {proto_id}: {e}"))?;
        }
    }

    Ok(fn_ids)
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
    self_ref: Option<FuncRef>,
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

/// Lowers one instance of a pure-`i32` function body (either the outer function
/// or a 1-level inlined self-call when `return_merge` is `Some`).
#[allow(clippy::too_many_arguments)]
fn lower_pure_i32_body(
    b: &mut FunctionBuilder<'_>,
    shared: &mut PureI32Shared<'_>,
    frame: &mut PureI32Frame<'_>,
    entry_block_opt: Option<Block>,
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
    frame.pc_blocks[0] = entry_block_opt;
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
        for pc in 1..code_len {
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

    let mut cur_feasible = true;
    let mut terminated = false;
    let mut pc = 0usize;
    while pc < code_len {
        let instr = proto.code[pc];
        if pc > 0
            && let Some(blk) = frame.pc_blocks[pc]
        {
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
            Instr::Move { dst, src } => {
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
                let res_i32 = if let Some(inl) = inline_scratch.take() {
                    let cont_block = b.create_block();
                    b.append_block_param(cont_block, types::I32);
                    let mut inl_frame = inl.as_frame();
                    lower_pure_i32_body(
                        b,
                        shared,
                        &mut inl_frame,
                        None,
                        &call_args[..argc as usize],
                        &call_arg_bounds[..argc as usize],
                        None,
                        Some(cont_block),
                    );
                    b.switch_to_block(cont_block);
                    b.block_params(cont_block)[0]
                } else {
                    let callee = *shared.self_ref.get_or_insert_with(|| {
                        shared
                            .cl_module
                            .declare_func_in_func(shared.self_ifid, b.func)
                    });
                    let call = b.ins().call(callee, &call_args[..argc as usize]);
                    let raw = b.inst_results(call)[0];
                    let is_deopt = b.ins().icmp_imm_s(IntCC::SignedLessThan, raw, 0);
                    let deopt = get_pure_i32_deopt(b, &mut shared.deopt_block);
                    let ok = b.create_block();
                    b.ins().brif(is_deopt, deopt, &[], ok, &[]);
                    b.switch_to_block(ok);
                    b.ins().ireduce(types::I32, raw)
                };
                b.def_var(frame.vars[dst as usize], res_i32);
                frame.cur_bounds[dst as usize] = I32Range::TOP;
            }
            Instr::Return { val } => {
                let v = b.use_var(frame.vars[val as usize]);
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
        if let Some(cont_block) = return_merge {
            b.ins().jump(cont_block, &[shared.zero_i32.into()]);
        } else {
            let z = b.ins().iconst(types::I64, 0);
            b.ins().return_(&[z]);
        }
    }
}

/// Lowers a pure numeric function into raw unboxed `i32` Cranelift SSA with
/// zero NaN-boxing overhead, exact hardware overflow deoptimization, wrapping
/// bitwise-consumed arithmetic, dominating-bounds overflow elision, and 1-level
/// self-recursion inlining for small loop-free recursive bodies.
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
                if t > 0 && target_slot[t] == u32::MAX {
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
    entry_params[..params_slice.len()].copy_from_slice(params_slice);
    let entry_bounds = [I32Range::TOP; MAX_DIRECT_ARITY as usize];
    let zero_i32 = b.ins().iconst(types::I32, 0);

    let can_inline_self = code_len <= MAX_SELF_INLINE_CODE_LEN
        && !any_backedge
        && all_targets_in_code
        && matches!(self_call_count, 1..=2);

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
        self_ref: None,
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
    let inline_scratch = can_inline_self.then_some(&mut scratch.i32_inline);

    lower_pure_i32_body(
        &mut b,
        &mut shared,
        &mut outer_frame,
        Some(entry_block),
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
    for _ in 0..proto.arity {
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
    i32_twin: ClFuncId,
    helpers: &mut HelperTable,
    cl_module: &mut dyn ClModule,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: types::Type,
) -> Result<(), String> {
    let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let twin_ref = cl_module.declare_func_in_func(i32_twin, b.func);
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

    let mut all_int = emit_is_i32(&mut b, entry_params[2]);
    for i in 1..proto.arity as usize {
        let ok = emit_is_i32(&mut b, entry_params[2 + i]);
        all_int = b.ins().band(all_int, ok);
    }
    b.ins().brif(all_int, fast_call_blk, &[], fallback_blk, &[]);

    b.switch_to_block(fast_call_blk);
    let mut i32_args = [ctx_val; MAX_DIRECT_ARITY as usize];
    for i in 0..proto.arity as usize {
        i32_args[i] = b.ins().ireduce(types::I32, entry_params[2 + i]);
    }
    let call = b.ins().call(twin_ref, &i32_args[..proto.arity as usize]);
    let raw = b.inst_results(call)[0];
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

/// Lowers a pure numeric/boolean looping function into raw unboxed
/// `f64`/`i32`/`i8` Cranelift SSA with zero NaN-boxing, zero tag checks, and
/// zero deopt blocks.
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
    let zero_i32 = b.ins().iconst(types::I32, 0);
    let zero_i8 = b.ins().iconst(types::I8, 0);
    let mut entry_params = [zero_f64; MAX_DIRECT_ARITY as usize];
    if proto.arity > 0 {
        let params_slice = b.block_params(entry_block);
        entry_params[..params_slice.len()].copy_from_slice(params_slice);
    }

    let num_regs = proto.num_regs as usize;
    let arity = proto.arity as usize;
    let mut f64_vars: Vec<Option<Variable>> = Vec::with_capacity(num_regs);
    let mut i32_vars: Vec<Option<Variable>> = Vec::with_capacity(num_regs);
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

        let iv = if plan.reg_uses_i32[r] {
            let var = b.declare_var(types::I32);
            b.def_var(var, zero_i32);
            Some(var)
        } else {
            None
        };
        i32_vars.push(iv);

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

    let read_f64 = |b: &mut FunctionBuilder<'_>, state: &[PureF64RegTy], reg: u16| -> Value {
        match state[reg as usize] {
            PureF64RegTy::F64 => b.use_var(f64_vars[reg as usize].unwrap()),
            PureF64RegTy::I32 => {
                let iv = b.use_var(i32_vars[reg as usize].unwrap());
                b.ins().fcvt_from_sint(types::F64, iv)
            }
            _ => unreachable!("excluded by analyze_pure_f64_body"),
        }
    };

    let emit_num_cmp = |b: &mut FunctionBuilder<'_>,
                        state: &[PureF64RegTy],
                        local_i32_const: &[Option<i32>],
                        lhs: u16,
                        rhs: u16,
                        icc: IntCC,
                        swapped_icc: IntCC,
                        fcc: FloatCC|
     -> Value {
        match (state[lhs as usize], state[rhs as usize]) {
            (PureF64RegTy::I32, PureF64RegTy::I32) => {
                let a = b.use_var(i32_vars[lhs as usize].unwrap());
                let c = b.use_var(i32_vars[rhs as usize].unwrap());
                b.ins().icmp(icc, a, c)
            }
            (PureF64RegTy::I32, PureF64RegTy::F64) if local_i32_const[rhs as usize].is_some() => {
                let a = b.use_var(i32_vars[lhs as usize].unwrap());
                let imm = local_i32_const[rhs as usize].unwrap();
                b.ins().icmp_imm_s(icc, a, i64::from(imm))
            }
            (PureF64RegTy::F64, PureF64RegTy::I32) if local_i32_const[lhs as usize].is_some() => {
                let c = b.use_var(i32_vars[rhs as usize].unwrap());
                let imm = local_i32_const[lhs as usize].unwrap();
                b.ins().icmp_imm_s(swapped_icc, c, i64::from(imm))
            }
            _ => {
                let a = read_f64(b, state, lhs);
                let c = read_f64(b, state, rhs);
                b.ins().fcmp(fcc, a, c)
            }
        }
    };

    let mut local_i32_const: Vec<Option<i32>> = vec![None; num_regs];

    for start_pc in 0..proto.code.len() {
        let Some(ref entry_state) = plan.entry_states[start_pc] else {
            continue;
        };
        b.switch_to_block(pc_blocks[start_pc].unwrap());
        let mut state = entry_state.clone();
        local_i32_const.fill(None);
        let mut pc = start_pc;

        loop {
            if pc > start_pc && plan.is_target[pc] {
                b.ins().jump(pc_blocks[pc].unwrap(), &[]);
                break;
            }
            match proto.code[pc] {
                Instr::LoadInt { dst, imm } => {
                    if plan.reg_uses_i32[dst as usize] {
                        let v = b.ins().iconst(types::I32, i64::from(imm));
                        b.def_var(i32_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::I32;
                    } else {
                        let v = b.ins().f64const(f64::from(imm));
                        b.def_var(f64_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::F64;
                    }
                    local_i32_const[dst as usize] = Some(imm);
                }
                Instr::LoadConst { dst, idx } => match compiled.constants[idx as usize] {
                    ConstValue::Int(i) => {
                        if plan.reg_uses_i32[dst as usize] {
                            let v = b.ins().iconst(types::I32, i64::from(i));
                            b.def_var(i32_vars[dst as usize].unwrap(), v);
                            state[dst as usize] = PureF64RegTy::I32;
                        } else {
                            let v = b.ins().f64const(f64::from(i));
                            b.def_var(f64_vars[dst as usize].unwrap(), v);
                            state[dst as usize] = PureF64RegTy::F64;
                        }
                        local_i32_const[dst as usize] = Some(i);
                    }
                    ConstValue::Float(f) => {
                        let v = b.ins().f64const(f);
                        b.def_var(f64_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::F64;
                        local_i32_const[dst as usize] = None;
                    }
                    ConstValue::Bool(val) => {
                        let v = b.ins().iconst(types::I8, i64::from(val));
                        b.def_var(bool_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::Bool;
                        local_i32_const[dst as usize] = None;
                    }
                    _ => unreachable!("excluded by analyze_pure_f64_body"),
                },
                Instr::LoadTrue { dst } => {
                    let v = b.ins().iconst(types::I8, 1);
                    b.def_var(bool_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = PureF64RegTy::Bool;
                    local_i32_const[dst as usize] = None;
                }
                Instr::LoadFalse { dst } => {
                    let v = b.ins().iconst(types::I8, 0);
                    b.def_var(bool_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = PureF64RegTy::Bool;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Move { dst, src } => match state[src as usize] {
                    PureF64RegTy::F64 | PureF64RegTy::I32 => {
                        let v = read_f64(&mut b, &state, src);
                        b.def_var(f64_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::F64;
                        local_i32_const[dst as usize] = local_i32_const[src as usize];
                    }
                    PureF64RegTy::Bool => {
                        let v = b.use_var(bool_vars[src as usize].unwrap());
                        b.def_var(bool_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = PureF64RegTy::Bool;
                        local_i32_const[dst as usize] = None;
                    }
                    PureF64RegTy::Invalid => unreachable!("excluded by analyze_pure_f64_body"),
                },
                Instr::Add { dst, lhs, rhs } => {
                    let a = read_f64(&mut b, &state, lhs);
                    let c = read_f64(&mut b, &state, rhs);
                    let r = b.ins().fadd(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Sub { dst, lhs, rhs } => {
                    let a = read_f64(&mut b, &state, lhs);
                    let c = read_f64(&mut b, &state, rhs);
                    let r = b.ins().fsub(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Mul { dst, lhs, rhs } => {
                    let a = read_f64(&mut b, &state, lhs);
                    let c = read_f64(&mut b, &state, rhs);
                    let r = b.ins().fmul(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Div { dst, lhs, rhs } => {
                    let a = read_f64(&mut b, &state, lhs);
                    let c = read_f64(&mut b, &state, rhs);
                    let r = b.ins().fdiv(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                    local_i32_const[dst as usize] = None;
                }
                Instr::AddIntImm { dst, lhs, imm } => {
                    let a = read_f64(&mut b, &state, lhs);
                    let c = b.ins().f64const(f64::from(imm));
                    let r = b.ins().fadd(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                    local_i32_const[dst as usize] = None;
                }
                Instr::SubIntImm { dst, lhs, imm } => {
                    let a = read_f64(&mut b, &state, lhs);
                    let c = b.ins().f64const(f64::from(imm));
                    let r = b.ins().fsub(a, c);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Inc { reg } => {
                    if state[reg as usize] == PureF64RegTy::I32 {
                        let a = b.use_var(i32_vars[reg as usize].unwrap());
                        let r = b.ins().iadd_imm_s(a, 1);
                        b.def_var(i32_vars[reg as usize].unwrap(), r);
                    } else {
                        let a = b.use_var(f64_vars[reg as usize].unwrap());
                        let one = b.ins().f64const(1.0);
                        let r = b.ins().fadd(a, one);
                        b.def_var(f64_vars[reg as usize].unwrap(), r);
                        state[reg as usize] = PureF64RegTy::F64;
                    }
                    local_i32_const[reg as usize] = None;
                }
                Instr::Dec { reg } => {
                    if state[reg as usize] == PureF64RegTy::I32 {
                        let a = b.use_var(i32_vars[reg as usize].unwrap());
                        let r = b.ins().iadd_imm_s(a, -1);
                        b.def_var(i32_vars[reg as usize].unwrap(), r);
                    } else {
                        let a = b.use_var(f64_vars[reg as usize].unwrap());
                        let one = b.ins().f64const(1.0);
                        let r = b.ins().fsub(a, one);
                        b.def_var(f64_vars[reg as usize].unwrap(), r);
                        state[reg as usize] = PureF64RegTy::F64;
                    }
                    local_i32_const[reg as usize] = None;
                }
                Instr::Neg { dst, src } => {
                    let a = read_f64(&mut b, &state, src);
                    let r = b.ins().fneg(a);
                    b.def_var(f64_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::F64;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Not { dst, src } => {
                    let r = match state[src as usize] {
                        PureF64RegTy::Bool => {
                            let v = b.use_var(bool_vars[src as usize].unwrap());
                            b.ins().icmp_imm_s(IntCC::Equal, v, 0)
                        }
                        PureF64RegTy::I32 => {
                            let v = b.use_var(i32_vars[src as usize].unwrap());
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
                    local_i32_const[dst as usize] = None;
                }
                Instr::Lt { dst, lhs, rhs } => {
                    let r = emit_num_cmp(
                        &mut b,
                        &state,
                        &local_i32_const,
                        lhs,
                        rhs,
                        IntCC::SignedLessThan,
                        IntCC::SignedGreaterThan,
                        FloatCC::LessThan,
                    );
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Le { dst, lhs, rhs } => {
                    let r = emit_num_cmp(
                        &mut b,
                        &state,
                        &local_i32_const,
                        lhs,
                        rhs,
                        IntCC::SignedLessThanOrEqual,
                        IntCC::SignedGreaterThanOrEqual,
                        FloatCC::LessThanOrEqual,
                    );
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Gt { dst, lhs, rhs } => {
                    let r = emit_num_cmp(
                        &mut b,
                        &state,
                        &local_i32_const,
                        lhs,
                        rhs,
                        IntCC::SignedGreaterThan,
                        IntCC::SignedLessThan,
                        FloatCC::GreaterThan,
                    );
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Ge { dst, lhs, rhs } => {
                    let r = emit_num_cmp(
                        &mut b,
                        &state,
                        &local_i32_const,
                        lhs,
                        rhs,
                        IntCC::SignedGreaterThanOrEqual,
                        IntCC::SignedLessThanOrEqual,
                        FloatCC::GreaterThanOrEqual,
                    );
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                    local_i32_const[dst as usize] = None;
                }
                Instr::StrictEq { dst, lhs, rhs } => {
                    let r = match (state[lhs as usize], state[rhs as usize]) {
                        (
                            PureF64RegTy::F64 | PureF64RegTy::I32,
                            PureF64RegTy::F64 | PureF64RegTy::I32,
                        ) => emit_num_cmp(
                            &mut b,
                            &state,
                            &local_i32_const,
                            lhs,
                            rhs,
                            IntCC::Equal,
                            IntCC::Equal,
                            FloatCC::Equal,
                        ),
                        (PureF64RegTy::Bool, PureF64RegTy::Bool) => {
                            let a = b.use_var(bool_vars[lhs as usize].unwrap());
                            let c = b.use_var(bool_vars[rhs as usize].unwrap());
                            b.ins().icmp(IntCC::Equal, a, c)
                        }
                        (PureF64RegTy::F64 | PureF64RegTy::I32, PureF64RegTy::Bool)
                        | (PureF64RegTy::Bool, PureF64RegTy::F64 | PureF64RegTy::I32) => {
                            b.ins().iconst(types::I8, 0)
                        }
                        _ => unreachable!("excluded by analyze_pure_f64_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                    local_i32_const[dst as usize] = None;
                }
                Instr::StrictNe { dst, lhs, rhs } => {
                    let r = match (state[lhs as usize], state[rhs as usize]) {
                        (
                            PureF64RegTy::F64 | PureF64RegTy::I32,
                            PureF64RegTy::F64 | PureF64RegTy::I32,
                        ) => emit_num_cmp(
                            &mut b,
                            &state,
                            &local_i32_const,
                            lhs,
                            rhs,
                            IntCC::NotEqual,
                            IntCC::NotEqual,
                            FloatCC::NotEqual,
                        ),
                        (PureF64RegTy::Bool, PureF64RegTy::Bool) => {
                            let a = b.use_var(bool_vars[lhs as usize].unwrap());
                            let c = b.use_var(bool_vars[rhs as usize].unwrap());
                            b.ins().icmp(IntCC::NotEqual, a, c)
                        }
                        (PureF64RegTy::F64 | PureF64RegTy::I32, PureF64RegTy::Bool)
                        | (PureF64RegTy::Bool, PureF64RegTy::F64 | PureF64RegTy::I32) => {
                            b.ins().iconst(types::I8, 1)
                        }
                        _ => unreachable!("excluded by analyze_pure_f64_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = PureF64RegTy::Bool;
                    local_i32_const[dst as usize] = None;
                }
                Instr::Jump { target } => {
                    b.ins().jump(pc_blocks[target as usize].unwrap(), &[]);
                    break;
                }
                Instr::JumpIfFalse { cond, target } => {
                    let truthy = match state[cond as usize] {
                        PureF64RegTy::Bool => b.use_var(bool_vars[cond as usize].unwrap()),
                        PureF64RegTy::I32 => {
                            let v = b.use_var(i32_vars[cond as usize].unwrap());
                            b.ins().icmp_imm_s(IntCC::NotEqual, v, 0)
                        }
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
                        PureF64RegTy::I32 => {
                            let v = b.use_var(i32_vars[cond as usize].unwrap());
                            b.ins().icmp_imm_s(IntCC::NotEqual, v, 0)
                        }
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
                    let cond = emit_num_cmp(
                        &mut b,
                        &state,
                        &local_i32_const,
                        lhs,
                        rhs,
                        IntCC::SignedLessThan,
                        IntCC::SignedGreaterThan,
                        FloatCC::LessThan,
                    );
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
                    let cond = emit_num_cmp(
                        &mut b,
                        &state,
                        &local_i32_const,
                        lhs,
                        rhs,
                        IntCC::SignedLessThanOrEqual,
                        IntCC::SignedGreaterThanOrEqual,
                        FloatCC::LessThanOrEqual,
                    );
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
                    let cond = if state[lhs as usize] == PureF64RegTy::I32 {
                        let a = b.use_var(i32_vars[lhs as usize].unwrap());
                        b.ins().icmp_imm_s(IntCC::SignedLessThan, a, i64::from(imm))
                    } else {
                        let a = b.use_var(f64_vars[lhs as usize].unwrap());
                        let c = b.ins().f64const(f64::from(imm));
                        b.ins().fcmp(FloatCC::LessThan, a, c)
                    };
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
                    let v = read_f64(&mut b, &state, val);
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

/// Lowers an `i32` + non-escaping local dense-array looping function into raw
/// unboxed `i32`/`i8` Cranelift SSA with register-resident `(data, len, cap)`
/// buffers, range-driven overflow/bounds elimination, and clean deoptimization
/// fallback on overflow or out-of-bounds access.
#[allow(clippy::too_many_arguments)]
fn lower_i32_array_function(
    compiled: &CompiledModule,
    proto: &FunctionProto,
    plan: &I32ArrayPlan,
    helpers: &mut HelperTable,
    cl_module: &mut dyn ClModule,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: types::Type,
) -> Result<(), String> {
    let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let code_len = proto.code.len();
    let num_regs = proto.num_regs as usize;
    let arity = proto.arity as usize;

    let (grow_fn, free_fn, grow_slot) = if plan.has_push {
        let grow_id = helpers.get_or_declare(cl_module, Helper::LocalBufGrow)?;
        let free_id = helpers.get_or_declare(cl_module, Helper::LocalBufFree)?;
        let grow_ref = cl_module.declare_func_in_func(grow_id, b.func);
        let free_ref = cl_module.declare_func_in_func(free_id, b.func);
        let slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (2 * ptr_bytes) as u32,
            3,
        ));
        (Some(grow_ref), Some(free_ref), Some(slot))
    } else {
        (None, None, None)
    };

    let entry_block = b.create_block();
    let mut pc_blocks: Vec<Option<Block>> = vec![None; code_len];
    let mut target_slot: Vec<u32> = vec![u32::MAX; code_len];
    let mut target_count = 0usize;
    for (pc, state) in plan.entry_states.iter().enumerate() {
        if state.is_some() {
            pc_blocks[pc] = Some(b.create_block());
            target_slot[pc] = target_count as u32;
            target_count += 1;
        }
    }

    let num_guarded = plan.guarded_loops.len();
    let mut loop_guard_blks: Vec<Block> = Vec::with_capacity(num_guarded);
    let mut loop_body_blks: Vec<Block> = Vec::with_capacity(num_guarded);
    let mut loop_latch_blks: Vec<Block> = Vec::with_capacity(num_guarded);
    for _ in 0..num_guarded {
        loop_guard_blks.push(b.create_block());
        loop_body_blks.push(b.create_block());
        loop_latch_blks.push(b.create_block());
    }

    // Track which target blocks receive a backward jump (excluding internal
    // backedges of guarded loops, which are redirected to `loop_latch_blks`).
    let mut has_backedge = vec![false; code_len];
    for (pc, &instr) in proto.code.iter().enumerate() {
        if let Some(t) = instr_jump_target(instr) {
            let t = t as usize;
            if t <= pc && t < code_len {
                let is_guarded_backedge = plan.hdr_to_loop[t].is_some_and(|idx| {
                    let lp = &plan.guarded_loops[idx];
                    pc > lp.hdr_pc && pc < lp.exit_pc
                });
                if !is_guarded_backedge {
                    has_backedge[t] = true;
                }
            }
        }
    }

    let mut block_bounds = vec![I32Range::TOP; target_count * num_regs];
    let mut block_init = vec![false; target_count];
    if target_slot[0] != u32::MAX {
        block_init[target_slot[0] as usize] = true;
    }
    for pc in 0..code_len {
        if has_backedge[pc] && target_slot[pc] != u32::MAX {
            block_init[target_slot[pc] as usize] = true;
        }
    }

    let ret_block = b.create_block();
    b.append_block_param(ret_block, types::I32);
    let deopt_block = b.create_block();
    b.set_cold_block(deopt_block);

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let zero_i32 = b.ins().iconst(types::I32, 0);
    let zero_i8 = b.ins().iconst(types::I8, 0);
    let zero_ptr = b.ins().iconst(ptr_ty, 0);
    let mut entry_params = [zero_i32; MAX_DIRECT_ARITY as usize];
    let params_slice = b.block_params(entry_block);
    entry_params[..params_slice.len()].copy_from_slice(params_slice);

    let mut i32_vars: Vec<Option<Variable>> = Vec::with_capacity(num_regs);
    let mut bool_vars: Vec<Option<Variable>> = Vec::with_capacity(num_regs);
    for r in 0..num_regs {
        let iv = if plan.reg_uses_i32[r] {
            let var = b.declare_var(types::I32);
            let init = if r < arity { entry_params[r] } else { zero_i32 };
            b.def_var(var, init);
            Some(var)
        } else {
            None
        };
        i32_vars.push(iv);

        let bv = if plan.reg_uses_bool[r] {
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
    let mut arr_cap = [Variable::from_u32(0); MAX_LOCAL_ARRAYS];
    for slot in 0..plan.num_arrays {
        let dv = b.declare_var(ptr_ty);
        let lv = b.declare_var(ptr_ty);
        let cv = b.declare_var(ptr_ty);
        b.def_var(dv, zero_ptr);
        b.def_var(lv, zero_ptr);
        b.def_var(cv, zero_ptr);
        arr_data[slot] = dv;
        arr_len[slot] = lv;
        arr_cap[slot] = cv;
    }

    b.ins().jump(pc_blocks[0].unwrap(), &[]);

    let resolve_target = |from_pc: usize, target_pc: usize| -> Block {
        if let Some(loop_idx) = plan.hdr_to_loop[target_pc] {
            let lp = &plan.guarded_loops[loop_idx];
            if from_pc > lp.hdr_pc && from_pc < lp.exit_pc {
                return loop_latch_blks[loop_idx];
            }
        }
        pc_blocks[target_pc].unwrap()
    };

    let emit_loop_cmp = |b: &mut FunctionBuilder<'_>, iv_reg: u16, cmp: I32LoopCmp| -> Value {
        let a = b.use_var(i32_vars[iv_reg as usize].unwrap());
        match cmp {
            I32LoopCmp::Lt(rhs) => {
                let c = b.use_var(i32_vars[rhs as usize].unwrap());
                b.ins().icmp(IntCC::SignedLessThan, a, c)
            }
            I32LoopCmp::Le(rhs) => {
                let c = b.use_var(i32_vars[rhs as usize].unwrap());
                b.ins().icmp(IntCC::SignedLessThanOrEqual, a, c)
            }
            I32LoopCmp::LtImm(imm) => b.ins().icmp_imm_s(IntCC::SignedLessThan, a, i64::from(imm)),
        }
    };

    let mut cur_bounds = vec![I32Range::TOP; num_regs];
    let mut taken_bounds = vec![I32Range::TOP; num_regs];

    for start_pc in 0..code_len {
        let Some(ref entry_state) = plan.entry_states[start_pc] else {
            continue;
        };
        b.switch_to_block(pc_blocks[start_pc].unwrap());
        let mut state = entry_state.clone();
        let slot = target_slot[start_pc] as usize;
        if block_init[slot] {
            let base = slot * num_regs;
            cur_bounds.copy_from_slice(&block_bounds[base..base + num_regs]);
        } else {
            cur_bounds.fill(I32Range::TOP);
        }
        let mut cur_feasible = true;
        let mut pc = start_pc;

        loop {
            if pc > start_pc && plan.is_target[pc] {
                if cur_feasible {
                    merge_target_bounds(
                        pc,
                        &cur_bounds,
                        &target_slot,
                        &mut block_bounds,
                        &mut block_init,
                        num_regs,
                    );
                }
                b.ins().jump(pc_blocks[pc].unwrap(), &[]);
                break;
            }

            if let Some(loop_idx) = plan.hdr_to_loop[pc] {
                let lp = &plan.guarded_loops[loop_idx];
                let exit_blk = resolve_target(pc, lp.exit_pc);

                // Merge conservative exit bounds into `lp.exit_pc` (covering both
                // entry-time exit and post-iteration exit from `loop_latch_blks`).
                if cur_feasible && lp.exit_pc > pc {
                    taken_bounds.copy_from_slice(&cur_bounds);
                    for (r, &written) in lp.written_regs.iter().enumerate() {
                        if written {
                            taken_bounds[r] = I32Range::TOP;
                        }
                    }
                    merge_target_bounds(
                        lp.exit_pc,
                        &taken_bounds,
                        &target_slot,
                        &mut block_bounds,
                        &mut block_init,
                        num_regs,
                    );
                }

                // 1. Entry header block (currently active): check loop condition
                //    first so 0-iteration loops (e.g. `sieve(-1)`) never enter
                //    `guard_blk` or spuriously deopt.
                let entry_cond = emit_loop_cmp(&mut b, lp.iv_reg, lp.cmp);
                b.ins()
                    .brif(entry_cond, loop_guard_blks[loop_idx], &[], exit_blk, &[]);

                // 2. Entry guard block (executes once per entered loop).
                b.switch_to_block(loop_guard_blks[loop_idx]);
                let mut all_ok: Option<Value> = None;
                let mut and_cond = |b: &mut FunctionBuilder<'_>, cond: Value| {
                    all_ok = Some(match all_ok {
                        Some(prev) => b.ins().band(prev, cond),
                        None => cond,
                    });
                };

                let need_non_neg_iv = lp.guarded_arr_mask != 0 || !lp.guarded_inc_pcs.is_empty();
                let iv_val = if need_non_neg_iv {
                    let v = b.use_var(i32_vars[lp.iv_reg as usize].unwrap());
                    if cur_bounds[lp.iv_reg as usize].min < 0 {
                        let c = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, v, 0);
                        and_cond(&mut b, c);
                    }
                    Some(v)
                } else {
                    None
                };

                // Guard step > 0 (if dynamic) and induction-variable non-overflow.
                let max_iv_val = match lp.cmp {
                    I32LoopCmp::Le(limit_reg) => {
                        let lim = b.use_var(i32_vars[limit_reg as usize].unwrap());
                        match lp.step {
                            I32LoopStep::Const(k) => {
                                let max_lim = i32::MAX - k;
                                if cur_bounds[limit_reg as usize].max > max_lim {
                                    let c = b.ins().icmp_imm_s(
                                        IntCC::SignedLessThanOrEqual,
                                        lim,
                                        i64::from(max_lim),
                                    );
                                    and_cond(&mut b, c);
                                }
                            }
                            I32LoopStep::Reg(step_reg) => {
                                let step = b.use_var(i32_vars[step_reg as usize].unwrap());
                                if cur_bounds[step_reg as usize].min <= 0 {
                                    let step_ok =
                                        b.ins().icmp_imm_s(IntCC::SignedGreaterThan, step, 0);
                                    and_cond(&mut b, step_ok);
                                }
                                let i32_max = b.ins().iconst(types::I32, i64::from(i32::MAX));
                                let max_lim = b.ins().isub(i32_max, step);
                                let ovf_ok =
                                    b.ins().icmp(IntCC::SignedLessThanOrEqual, lim, max_lim);
                                and_cond(&mut b, ovf_ok);
                            }
                        }
                        Some(lim)
                    }
                    I32LoopCmp::Lt(limit_reg) => {
                        let lim = b.use_var(i32_vars[limit_reg as usize].unwrap());
                        let mut lim_m1 = None;
                        match lp.step {
                            I32LoopStep::Const(1) => {}
                            I32LoopStep::Const(k) => {
                                let max_lim = i32::MAX - (k - 1);
                                if cur_bounds[limit_reg as usize].max > max_lim {
                                    let c = b.ins().icmp_imm_s(
                                        IntCC::SignedLessThanOrEqual,
                                        lim,
                                        i64::from(max_lim),
                                    );
                                    and_cond(&mut b, c);
                                }
                            }
                            I32LoopStep::Reg(step_reg) => {
                                let step = b.use_var(i32_vars[step_reg as usize].unwrap());
                                if cur_bounds[step_reg as usize].min <= 0 {
                                    let step_ok =
                                        b.ins().icmp_imm_s(IntCC::SignedGreaterThan, step, 0);
                                    and_cond(&mut b, step_ok);
                                }
                                let lm1 = b.ins().iadd_imm_s(lim, -1);
                                lim_m1 = Some(lm1);
                                let i32_max = b.ins().iconst(types::I32, i64::from(i32::MAX));
                                let max_iv = b.ins().isub(i32_max, step);
                                let ovf_ok =
                                    b.ins().icmp(IntCC::SignedLessThanOrEqual, lm1, max_iv);
                                and_cond(&mut b, ovf_ok);
                            }
                        }
                        if !lp.guarded_inc_pcs.is_empty() {
                            Some(lim_m1.unwrap_or_else(|| b.ins().iadd_imm_s(lim, -1)))
                        } else {
                            None
                        }
                    }
                    I32LoopCmp::LtImm(imm) => {
                        let max_iv_c = i32::from(imm) - 1;
                        if let I32LoopStep::Reg(step_reg) = lp.step {
                            let step = b.use_var(i32_vars[step_reg as usize].unwrap());
                            if cur_bounds[step_reg as usize].min <= 0 {
                                let step_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, step, 0);
                                and_cond(&mut b, step_ok);
                            }
                            let i32_max = b.ins().iconst(types::I32, i64::from(i32::MAX));
                            let max_iv = b.ins().isub(i32_max, step);
                            let ovf_ok = b.ins().icmp_imm_s(
                                IntCC::SignedGreaterThanOrEqual,
                                max_iv,
                                i64::from(max_iv_c),
                            );
                            and_cond(&mut b, ovf_ok);
                        }
                        if !lp.guarded_inc_pcs.is_empty() {
                            Some(b.ins().iconst(types::I32, i64::from(max_iv_c)))
                        } else {
                            None
                        }
                    }
                };

                // Guard loop-invariant array lengths for slots not already covered
                // by an enclosing guarded loop.
                let arr_mask_to_check = lp.guarded_arr_mask & !lp.inherited_arr_mask;
                if arr_mask_to_check != 0 {
                    let (lim_ptr, cc) = match lp.cmp {
                        I32LoopCmp::Le(limit_reg) => {
                            let lim = b.use_var(i32_vars[limit_reg as usize].unwrap());
                            let lp_val = if ptr_ty == types::I32 {
                                lim
                            } else {
                                b.ins().sextend(ptr_ty, lim)
                            };
                            (lp_val, IntCC::UnsignedLessThan)
                        }
                        I32LoopCmp::Lt(limit_reg) => {
                            let lim = b.use_var(i32_vars[limit_reg as usize].unwrap());
                            let lp_val = if ptr_ty == types::I32 {
                                lim
                            } else {
                                b.ins().sextend(ptr_ty, lim)
                            };
                            (lp_val, IntCC::UnsignedLessThanOrEqual)
                        }
                        I32LoopCmp::LtImm(imm) => (
                            b.ins().iconst(ptr_ty, i64::from(imm)),
                            IntCC::UnsignedLessThanOrEqual,
                        ),
                    };
                    for (slot, &len_var) in arr_len.iter().enumerate().take(plan.num_arrays) {
                        if (arr_mask_to_check & (1u8 << slot)) != 0 {
                            let len = b.use_var(len_var);
                            let c = b.ins().icmp(cc, lim_ptr, len);
                            and_cond(&mut b, c);
                        }
                    }
                }

                // Guard secondary monotonic counters (`acc++` at most once per
                // iteration): `acc_init <= (i32::MAX - 1) - (max_iv - iv_start)`.
                if !lp.guarded_inc_pcs.is_empty() {
                    let span = b.ins().isub(max_iv_val.unwrap(), iv_val.unwrap());
                    let max_m1 = b.ins().iconst(types::I32, i64::from(i32::MAX - 1));
                    let max_acc = b.ins().isub(max_m1, span);
                    for &(_, acc_reg) in &lp.guarded_inc_pcs {
                        let acc_init = b.use_var(i32_vars[acc_reg as usize].unwrap());
                        let c = b
                            .ins()
                            .icmp(IntCC::SignedLessThanOrEqual, acc_init, max_acc);
                        and_cond(&mut b, c);
                    }
                }

                if let Some(ok) = all_ok {
                    b.ins()
                        .brif(ok, loop_body_blks[loop_idx], &[], deopt_block, &[]);
                } else {
                    b.ins().jump(loop_body_blks[loop_idx], &[]);
                }

                // 3. Latch header block (target of internal backedges): re-check
                //    only the loop exit condition without re-running guards.
                b.switch_to_block(loop_latch_blks[loop_idx]);
                let latch_cond = emit_loop_cmp(&mut b, lp.iv_reg, lp.cmp);
                b.ins()
                    .brif(latch_cond, loop_body_blks[loop_idx], &[], exit_blk, &[]);

                // 4. Loop body block: reset bounds for loop-modified registers and
                //    install the proven monotonic bounds for `lp.iv_reg`.
                b.switch_to_block(loop_body_blks[loop_idx]);
                let entry_iv = cur_bounds[lp.iv_reg as usize];
                for (r, &written) in lp.written_regs.iter().enumerate() {
                    if written {
                        cur_bounds[r] = I32Range::TOP;
                    }
                }
                let iv_min = if need_non_neg_iv {
                    entry_iv.min.max(0)
                } else {
                    entry_iv.min
                };
                let iv_max = match lp.cmp {
                    I32LoopCmp::LtImm(imm) => i32::from(imm) - 1,
                    I32LoopCmp::Le(_) | I32LoopCmp::Lt(_) => i32::MAX - 1,
                };
                cur_bounds[lp.iv_reg as usize] = if iv_min <= iv_max {
                    I32Range {
                        min: iv_min,
                        max: iv_max,
                    }
                } else {
                    I32Range::TOP
                };
                pc += 1;
                continue;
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
                        let v = b.ins().iconst(types::I8, i64::from(val));
                        b.def_var(bool_vars[dst as usize].unwrap(), v);
                        state[dst as usize] = I32ArrRegTy::Bool;
                        cur_bounds[dst as usize] = I32Range::TOP;
                    }
                    _ => unreachable!("excluded by analyze_i32_array_body"),
                },
                Instr::LoadTrue { dst } => {
                    let v = b.ins().iconst(types::I8, 1);
                    b.def_var(bool_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::LoadFalse { dst } => {
                    let v = b.ins().iconst(types::I8, 0);
                    b.def_var(bool_vars[dst as usize].unwrap(), v);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::NewArray { dst, count: 0, .. } => {
                    let mut slot = 0u8;
                    for &prev in &proto.code[..pc] {
                        if matches!(prev, Instr::NewArray { .. }) {
                            slot += 1;
                        }
                    }
                    state[dst as usize] = I32ArrRegTy::LocalArr(slot);
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Move { dst, src } => match state[src as usize] {
                    I32ArrRegTy::I32 => {
                        let v = b.use_var(i32_vars[src as usize].unwrap());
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
                    I32ArrRegTy::LocalArr(slot) => {
                        state[dst as usize] = I32ArrRegTy::LocalArr(slot);
                        cur_bounds[dst as usize] = I32Range::TOP;
                    }
                    I32ArrRegTy::Invalid => unreachable!("excluded by analyze_i32_array_body"),
                },
                Instr::Add { dst, lhs, rhs } => {
                    let a_range = cur_bounds[lhs as usize];
                    let b_range = cur_bounds[rhs as usize];
                    let exact = i32_in_range(
                        i64::from(a_range.min) + i64::from(b_range.min),
                        i64::from(a_range.max) + i64::from(b_range.max),
                    );
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let sum = if plan.update_to_loop[pc].is_some() || exact.is_some() {
                        b.ins().iadd(a, c)
                    } else {
                        let (sum, ovf) = b.ins().sadd_overflow(a, c);
                        let ok = b.create_block();
                        b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        sum
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), sum);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
                }
                Instr::AddIntImm { dst, lhs, imm } => {
                    let a_range = cur_bounds[lhs as usize];
                    let exact = i32_in_range(
                        i64::from(a_range.min) + i64::from(imm),
                        i64::from(a_range.max) + i64::from(imm),
                    );
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let sum = if plan.update_to_loop[pc].is_some() || exact.is_some() {
                        b.ins().iadd_imm_s(a, i64::from(imm))
                    } else {
                        let c = b.ins().iconst(types::I32, i64::from(imm));
                        let (sum, ovf) = b.ins().sadd_overflow(a, c);
                        let ok = b.create_block();
                        b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        sum
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), sum);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
                }
                Instr::Sub { dst, lhs, rhs } => {
                    let a_range = cur_bounds[lhs as usize];
                    let b_range = cur_bounds[rhs as usize];
                    let exact = i32_in_range(
                        i64::from(a_range.min) - i64::from(b_range.max),
                        i64::from(a_range.max) - i64::from(b_range.min),
                    );
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let diff = if exact.is_some() {
                        b.ins().isub(a, c)
                    } else {
                        let (diff, ovf) = b.ins().ssub_overflow(a, c);
                        let ok = b.create_block();
                        b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        diff
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), diff);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
                }
                Instr::SubIntImm { dst, lhs, imm } => {
                    let a_range = cur_bounds[lhs as usize];
                    let exact = i32_in_range(
                        i64::from(a_range.min) - i64::from(imm),
                        i64::from(a_range.max) - i64::from(imm),
                    );
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let diff = if exact.is_some() {
                        b.ins().iadd_imm_s(a, -i64::from(imm))
                    } else {
                        let c = b.ins().iconst(types::I32, i64::from(imm));
                        let (diff, ovf) = b.ins().ssub_overflow(a, c);
                        let ok = b.create_block();
                        b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        diff
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), diff);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = exact.unwrap_or(I32Range::TOP);
                }
                Instr::Mul { dst, lhs, rhs } => {
                    let a_range = cur_bounds[lhs as usize];
                    let b_range = cur_bounds[rhs as usize];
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
                    let prod = if exact.is_some() {
                        if let Some(imm) = b_range.as_const() {
                            let a = b.use_var(i32_vars[lhs as usize].unwrap());
                            b.ins().imul_imm_s(a, i64::from(imm))
                        } else if let Some(imm) = a_range.as_const() {
                            let c = b.use_var(i32_vars[rhs as usize].unwrap());
                            b.ins().imul_imm_s(c, i64::from(imm))
                        } else {
                            let a = b.use_var(i32_vars[lhs as usize].unwrap());
                            let c = b.use_var(i32_vars[rhs as usize].unwrap());
                            b.ins().imul(a, c)
                        }
                    } else {
                        let a = b.use_var(i32_vars[lhs as usize].unwrap());
                        let c = b.use_var(i32_vars[rhs as usize].unwrap());
                        let (prod, mut ovf) = b.ins().smul_overflow(a, c);
                        if can_be_neg_zero {
                            let is_zero = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                            let neg_bits = b.ins().bor(a, c);
                            let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, neg_bits, 0);
                            let neg_zero = b.ins().band(is_zero, any_neg);
                            ovf = b.ins().bor(ovf, neg_zero);
                        }
                        let ok = b.create_block();
                        b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        prod
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), prod);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = exact.unwrap_or_else(|| {
                        if a_range.min >= 0 && b_range.min >= 0 {
                            let lo = (i64::from(a_range.min) * i64::from(b_range.min))
                                .min(i64::from(i32::MAX))
                                as i32;
                            I32Range {
                                min: lo,
                                max: i32::MAX,
                            }
                        } else {
                            I32Range::TOP
                        }
                    });
                }
                Instr::Rem { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let is_zero = b.ins().icmp_imm_s(IntCC::Equal, c, 0);
                    let is_min = b.ins().icmp_imm_s(IntCC::Equal, a, i64::from(i32::MIN));
                    let is_neg1 = b.ins().icmp_imm_s(IntCC::Equal, c, -1);
                    let min_neg1 = b.ins().band(is_min, is_neg1);
                    let unsafe_div = b.ins().bor(is_zero, min_neg1);
                    let div_blk = b.create_block();
                    b.ins().brif(unsafe_div, deopt_block, &[], div_blk, &[]);
                    b.switch_to_block(div_blk);
                    let rem = b.ins().srem(a, c);
                    let rem_zero = b.ins().icmp_imm_s(IntCC::Equal, rem, 0);
                    let a_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, a, 0);
                    let neg_zero = b.ins().band(rem_zero, a_neg);
                    let ok = b.create_block();
                    b.ins().brif(neg_zero, deopt_block, &[], ok, &[]);
                    b.switch_to_block(ok);
                    b.def_var(i32_vars[dst as usize].unwrap(), rem);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::BitAnd { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let r = b.ins().band(a, c);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::BitOr { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let r = b.ins().bor(a, c);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::BitXor { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let r = b.ins().bxor(a, c);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Shl { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let amt = b.ins().band_imm_s(c, 0x1f);
                    let r = b.ins().ishl(a, amt);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Shr { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let amt = b.ins().band_imm_s(c, 0x1f);
                    let r = b.ins().sshr(a, amt);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::BitNot { dst, src } => {
                    let a = b.use_var(i32_vars[src as usize].unwrap());
                    let r = b.ins().bnot(a);
                    b.def_var(i32_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Inc { reg } => {
                    let a_range = cur_bounds[reg as usize];
                    let exact =
                        i32_in_range(i64::from(a_range.min) + 1, i64::from(a_range.max) + 1);
                    let a = b.use_var(i32_vars[reg as usize].unwrap());
                    let sum = if plan.update_to_loop[pc].is_some()
                        || plan.acc_inc_pcs[pc]
                        || exact.is_some()
                    {
                        b.ins().iadd_imm_s(a, 1)
                    } else {
                        let one = b.ins().iconst(types::I32, 1);
                        let (sum, ovf) = b.ins().sadd_overflow(a, one);
                        let ok = b.create_block();
                        b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        sum
                    };
                    b.def_var(i32_vars[reg as usize].unwrap(), sum);
                    state[reg as usize] = I32ArrRegTy::I32;
                    cur_bounds[reg as usize] = exact.unwrap_or(I32Range::TOP);
                }
                Instr::Dec { reg } => {
                    let a_range = cur_bounds[reg as usize];
                    let exact =
                        i32_in_range(i64::from(a_range.min) - 1, i64::from(a_range.max) - 1);
                    let a = b.use_var(i32_vars[reg as usize].unwrap());
                    let diff = if exact.is_some() {
                        b.ins().iadd_imm_s(a, -1)
                    } else {
                        let one = b.ins().iconst(types::I32, 1);
                        let (diff, ovf) = b.ins().ssub_overflow(a, one);
                        let ok = b.create_block();
                        b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                        b.switch_to_block(ok);
                        diff
                    };
                    b.def_var(i32_vars[reg as usize].unwrap(), diff);
                    state[reg as usize] = I32ArrRegTy::I32;
                    cur_bounds[reg as usize] = exact.unwrap_or(I32Range::TOP);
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
                    let a = b.use_var(i32_vars[src as usize].unwrap());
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
                            let v = b.use_var(i32_vars[src as usize].unwrap());
                            b.ins().icmp_imm_s(IntCC::Equal, v, 0)
                        }
                        _ => unreachable!("excluded by analyze_i32_array_body"),
                    };
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Lt { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let r = b.ins().icmp(IntCC::SignedLessThan, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Le { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let r = b.ins().icmp(IntCC::SignedLessThanOrEqual, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Gt { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let r = b.ins().icmp(IntCC::SignedGreaterThan, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::Ge { dst, lhs, rhs } => {
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let r = b.ins().icmp(IntCC::SignedGreaterThanOrEqual, a, c);
                    b.def_var(bool_vars[dst as usize].unwrap(), r);
                    state[dst as usize] = I32ArrRegTy::Bool;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::StrictEq { dst, lhs, rhs } => {
                    let r = match (state[lhs as usize], state[rhs as usize]) {
                        (I32ArrRegTy::I32, I32ArrRegTy::I32) => {
                            let a = b.use_var(i32_vars[lhs as usize].unwrap());
                            let c = b.use_var(i32_vars[rhs as usize].unwrap());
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
                            let a = b.use_var(i32_vars[lhs as usize].unwrap());
                            let c = b.use_var(i32_vars[rhs as usize].unwrap());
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
                    let I32ArrRegTy::LocalArr(slot) = state[obj as usize] else {
                        unreachable!("excluded by analyze_i32_array_body");
                    };
                    let len = b.use_var(arr_len[slot as usize]);
                    let len32 = if ptr_ty == types::I32 {
                        len
                    } else {
                        b.ins().ireduce(types::I32, len)
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), len32);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::CallMethod {
                    dst,
                    obj,
                    args_start,
                    argc: 1,
                    ..
                } => {
                    let I32ArrRegTy::LocalArr(slot) = state[obj as usize] else {
                        unreachable!("excluded by analyze_i32_array_body");
                    };
                    let slot = slot as usize;
                    let elem_kind = plan.elem_kinds[slot];
                    let elem_size: i32 = match elem_kind {
                        LocalElemKind::Bool => 1,
                        LocalElemKind::I32 => 4,
                        LocalElemKind::Unknown => {
                            unreachable!("excluded by analyze_i32_array_body")
                        }
                    };
                    let val = match elem_kind {
                        LocalElemKind::Bool => b.use_var(bool_vars[args_start as usize].unwrap()),
                        LocalElemKind::I32 => b.use_var(i32_vars[args_start as usize].unwrap()),
                        LocalElemKind::Unknown => {
                            unreachable!("excluded by analyze_i32_array_body")
                        }
                    };

                    let len = b.use_var(arr_len[slot]);
                    let cap = b.use_var(arr_cap[slot]);
                    let need_grow = b.ins().icmp(IntCC::Equal, len, cap);
                    let grow_blk = b.create_block();
                    b.set_cold_block(grow_blk);
                    let store_blk = b.create_block();
                    b.ins().brif(need_grow, grow_blk, &[], store_blk, &[]);

                    b.switch_to_block(grow_blk);
                    let cur_data = b.use_var(arr_data[slot]);
                    let gs = grow_slot.unwrap();
                    b.ins().stack_store(ptr_ty, cur_data, gs, 0);
                    b.ins().stack_store(ptr_ty, cap, gs, ptr_bytes);
                    let gs_addr = b.ins().stack_addr(ptr_ty, gs, 0);
                    let es_v = b.ins().iconst(types::I32, i64::from(elem_size));
                    let call = b.ins().call(grow_fn.unwrap(), &[gs_addr, es_v]);
                    let ok = b.inst_results(call)[0];
                    let ok_bool = b.ins().icmp_imm_s(IntCC::NotEqual, ok, 0);
                    let reload_blk = b.create_block();
                    b.ins().brif(ok_bool, reload_blk, &[], deopt_block, &[]);

                    b.switch_to_block(reload_blk);
                    let new_data = b.ins().stack_load(ptr_ty, ptr_ty, gs, 0);
                    let new_cap = b.ins().stack_load(ptr_ty, ptr_ty, gs, ptr_bytes);
                    b.def_var(arr_data[slot], new_data);
                    b.def_var(arr_cap[slot], new_cap);
                    b.ins().jump(store_blk, &[]);

                    b.switch_to_block(store_blk);
                    let data = b.use_var(arr_data[slot]);
                    let addr = if elem_size == 1 {
                        b.ins().iadd(data, len)
                    } else {
                        let off = b.ins().ishl_imm_s(len, 2);
                        b.ins().iadd(data, off)
                    };
                    b.ins().store(MachMemFlags::trusted(), val, addr, 0);
                    let new_len = b.ins().iadd_imm_s(len, 1);
                    b.def_var(arr_len[slot], new_len);
                    let len32 = if ptr_ty == types::I32 {
                        new_len
                    } else {
                        b.ins().ireduce(types::I32, new_len)
                    };
                    b.def_var(i32_vars[dst as usize].unwrap(), len32);
                    state[dst as usize] = I32ArrRegTy::I32;
                    cur_bounds[dst as usize] = I32Range::TOP;
                }
                Instr::GetElem { dst, obj, key } => {
                    let I32ArrRegTy::LocalArr(slot) = state[obj as usize] else {
                        unreachable!("excluded by analyze_i32_array_body");
                    };
                    let slot = slot as usize;
                    let idx32 = b.use_var(i32_vars[key as usize].unwrap());
                    let idx = if plan.unchecked_elem_pcs[pc] {
                        if ptr_ty == types::I32 {
                            idx32
                        } else {
                            b.ins().uextend(ptr_ty, idx32)
                        }
                    } else {
                        let idx = if ptr_ty == types::I32 {
                            idx32
                        } else {
                            b.ins().sextend(ptr_ty, idx32)
                        };
                        let len = b.use_var(arr_len[slot]);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx, len);
                        let ok_blk = b.create_block();
                        b.ins().brif(in_bounds, ok_blk, &[], deopt_block, &[]);
                        b.switch_to_block(ok_blk);
                        idx
                    };
                    let data = b.use_var(arr_data[slot]);
                    match plan.elem_kinds[slot] {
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
                    let I32ArrRegTy::LocalArr(slot) = state[obj as usize] else {
                        unreachable!("excluded by analyze_i32_array_body");
                    };
                    let slot = slot as usize;
                    let idx32 = b.use_var(i32_vars[key as usize].unwrap());
                    let idx = if plan.unchecked_elem_pcs[pc] {
                        if ptr_ty == types::I32 {
                            idx32
                        } else {
                            b.ins().uextend(ptr_ty, idx32)
                        }
                    } else {
                        let idx = if ptr_ty == types::I32 {
                            idx32
                        } else {
                            b.ins().sextend(ptr_ty, idx32)
                        };
                        let len = b.use_var(arr_len[slot]);
                        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx, len);
                        let ok_blk = b.create_block();
                        b.ins().brif(in_bounds, ok_blk, &[], deopt_block, &[]);
                        b.switch_to_block(ok_blk);
                        idx
                    };
                    let data = b.use_var(arr_data[slot]);
                    match plan.elem_kinds[slot] {
                        LocalElemKind::Bool => {
                            let v = b.use_var(bool_vars[val as usize].unwrap());
                            let addr = b.ins().iadd(data, idx);
                            b.ins().store(MachMemFlags::trusted(), v, addr, 0);
                        }
                        LocalElemKind::I32 => {
                            let v = b.use_var(i32_vars[val as usize].unwrap());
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
                    let target_pc = target as usize;
                    if cur_feasible && target_pc > pc {
                        merge_target_bounds(
                            target_pc,
                            &cur_bounds,
                            &target_slot,
                            &mut block_bounds,
                            &mut block_init,
                            num_regs,
                        );
                    }
                    b.ins().jump(resolve_target(pc, target_pc), &[]);
                    break;
                }
                Instr::JumpIfFalse { cond, target } => {
                    let target_pc = target as usize;
                    if cur_feasible && target_pc > pc {
                        merge_target_bounds(
                            target_pc,
                            &cur_bounds,
                            &target_slot,
                            &mut block_bounds,
                            &mut block_init,
                            num_regs,
                        );
                    }
                    let truthy = match state[cond as usize] {
                        I32ArrRegTy::Bool => b.use_var(bool_vars[cond as usize].unwrap()),
                        I32ArrRegTy::I32 => {
                            let v = b.use_var(i32_vars[cond as usize].unwrap());
                            b.ins().icmp_imm_s(IntCC::NotEqual, v, 0)
                        }
                        _ => unreachable!("excluded by analyze_i32_array_body"),
                    };
                    let tgt = resolve_target(pc, target_pc);
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                &cur_bounds,
                                &target_slot,
                                &mut block_bounds,
                                &mut block_init,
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
                    if cur_feasible && target_pc > pc {
                        merge_target_bounds(
                            target_pc,
                            &cur_bounds,
                            &target_slot,
                            &mut block_bounds,
                            &mut block_init,
                            num_regs,
                        );
                    }
                    let truthy = match state[cond as usize] {
                        I32ArrRegTy::Bool => b.use_var(bool_vars[cond as usize].unwrap()),
                        I32ArrRegTy::I32 => {
                            let v = b.use_var(i32_vars[cond as usize].unwrap());
                            b.ins().icmp_imm_s(IntCC::NotEqual, v, 0)
                        }
                        _ => unreachable!("excluded by analyze_i32_array_body"),
                    };
                    let tgt = resolve_target(pc, target_pc);
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                &cur_bounds,
                                &target_slot,
                                &mut block_bounds,
                                &mut block_init,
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
                            taken_bounds.copy_from_slice(&cur_bounds);
                            if refine_ge(&mut taken_bounds, lhs, rhs) {
                                merge_target_bounds(
                                    target_pc,
                                    &taken_bounds,
                                    &target_slot,
                                    &mut block_bounds,
                                    &mut block_init,
                                    num_regs,
                                );
                            }
                        }
                        if !refine_lt(&mut cur_bounds, lhs, rhs) {
                            cur_feasible = false;
                            cur_bounds.fill(I32Range::TOP);
                        }
                    }
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let cond = b.ins().icmp(IntCC::SignedLessThan, a, c);
                    let tgt = resolve_target(pc, target_pc);
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                &cur_bounds,
                                &target_slot,
                                &mut block_bounds,
                                &mut block_init,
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
                            taken_bounds.copy_from_slice(&cur_bounds);
                            if refine_gt(&mut taken_bounds, lhs, rhs) {
                                merge_target_bounds(
                                    target_pc,
                                    &taken_bounds,
                                    &target_slot,
                                    &mut block_bounds,
                                    &mut block_init,
                                    num_regs,
                                );
                            }
                        }
                        if !refine_le(&mut cur_bounds, lhs, rhs) {
                            cur_feasible = false;
                            cur_bounds.fill(I32Range::TOP);
                        }
                    }
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let c = b.use_var(i32_vars[rhs as usize].unwrap());
                    let cond = b.ins().icmp(IntCC::SignedLessThanOrEqual, a, c);
                    let tgt = resolve_target(pc, target_pc);
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                &cur_bounds,
                                &target_slot,
                                &mut block_bounds,
                                &mut block_init,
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
                            taken_bounds.copy_from_slice(&cur_bounds);
                            if refine_ge_imm(&mut taken_bounds, lhs, imm) {
                                merge_target_bounds(
                                    target_pc,
                                    &taken_bounds,
                                    &target_slot,
                                    &mut block_bounds,
                                    &mut block_init,
                                    num_regs,
                                );
                            }
                        }
                        if !refine_lt_imm(&mut cur_bounds, lhs, imm) {
                            cur_feasible = false;
                            cur_bounds.fill(I32Range::TOP);
                        }
                    }
                    let a = b.use_var(i32_vars[lhs as usize].unwrap());
                    let cond = b.ins().icmp_imm_s(IntCC::SignedLessThan, a, i64::from(imm));
                    let tgt = resolve_target(pc, target_pc);
                    let next_pc = pc + 1;
                    if plan.is_target[next_pc] {
                        if cur_feasible {
                            merge_target_bounds(
                                next_pc,
                                &cur_bounds,
                                &target_slot,
                                &mut block_bounds,
                                &mut block_init,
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
                    let v = b.use_var(i32_vars[val as usize].unwrap());
                    b.ins().jump(ret_block, &[v.into()]);
                    break;
                }
                Instr::Nop => {}
                _ => unreachable!("excluded by analyze_i32_array_body"),
            }
            pc += 1;
        }
    }

    let emit_free_all = |b: &mut FunctionBuilder<'_>| {
        let Some(free_ref) = free_fn else {
            return;
        };
        for slot in 0..plan.num_arrays {
            let elem_size: i32 = match plan.elem_kinds[slot] {
                LocalElemKind::Bool => 1,
                LocalElemKind::I32 => 4,
                LocalElemKind::Unknown => continue,
            };
            let cap = b.use_var(arr_cap[slot]);
            let has_alloc = b.ins().icmp_imm_s(IntCC::NotEqual, cap, 0);
            let do_free = b.create_block();
            let next = b.create_block();
            b.ins().brif(has_alloc, do_free, &[], next, &[]);

            b.switch_to_block(do_free);
            let data = b.use_var(arr_data[slot]);
            let es_v = b.ins().iconst(types::I32, i64::from(elem_size));
            b.ins().call(free_ref, &[data, cap, es_v]);
            b.ins().jump(next, &[]);

            b.switch_to_block(next);
        }
    };

    b.switch_to_block(ret_block);
    let ret_i32 = b.block_params(ret_block)[0];
    emit_free_all(&mut b);
    let ret64 = b.ins().uextend(types::I64, ret_i32);
    b.ins().return_(&[ret64]);

    b.switch_to_block(deopt_block);
    emit_free_all(&mut b);
    let sentinel = b.ins().iconst(types::I64, I32_DEOPT_SENTINEL);
    b.ins().return_(&[sentinel]);

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
    Ok(())
}

/// Computes the maximum stack-passed argument count across all instructions in `proto`.
fn max_stack_args(proto: &FunctionProto) -> u32 {
    let mut max_args: u32 = 0;
    for &instr in &proto.code {
        match instr {
            Instr::Call { argc, .. }
            | Instr::CallMethod { argc, .. }
            | Instr::CallKnown { argc, .. }
            | Instr::Construct { argc, .. } => max_args = max_args.max(u32::from(argc)),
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
    i32_twin: Option<ClFuncId>,
    one_shot_entry: bool,
    helpers: &mut HelperTable,
    cl_module: &mut dyn ClModule,
    scratch: &mut CompilerScratch,
    ptr_ty: types::Type,
) -> Result<(), String> {
    let mut b = FunctionBuilder::new(&mut scratch.ctx.func, &mut scratch.fb_ctx);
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
    let exc_block = b.create_block();
    b.set_cold_block(exc_block);
    let uses_floats = proto_uses_floats(compiled, proto);
    // When `one_shot_entry` is true, the top-level script has no loops and
    // executes once. Emit direct helper calls to keep codegen and object size lean.
    let cold_fallback = one_shot_entry;
    let has_loop = has_backward_jump(proto);

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let params_slice = b.block_params(entry_block);
    let mut entry_params = [params_slice[0]; 2 + MAX_DIRECT_ARITY as usize];
    entry_params[..params_slice.len()].copy_from_slice(params_slice);
    let ctx_val = entry_params[0];
    let this_val = entry_params[1];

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

    let may_gc_any = proto
        .code
        .iter()
        .enumerate()
        .any(|(pc, &instr)| may_gc(pc, instr));
    let need_live_out = has_fusable_cond_branch(&proto.code, pc_blocks);
    let (call_roots, live_out) =
        scratch
            .liveness
            .analyze(proto, &compiled.constants, may_gc_any, need_live_out);
    let known = &mut scratch.known_vals;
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

    // Cache this function's IC table pointer once at function entry (IC slice never moves!).
    let fn_ics_ptr = if !cold_fallback && proto.ic_count > 0 {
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
    let code_len = proto.code.len();
    let mut pc = 0usize;

    while pc < code_len {
        let instr = proto.code[pc];
        if pc > 0
            && let Some(blk) = pc_blocks[pc]
        {
            if !terminated {
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            if !cold_fallback {
                known.load_block_entry(pc);
            }
            terminated = false;
        }
        if terminated {
            pc += 1;
            continue;
        }

        // Fuse `Lt`/`Le`/`Gt`/`Ge`/`StrictEq`/`StrictNe`/`Not` followed by
        // `JumpIfFalse`/`JumpIfTrue` on a dead destination register directly
        // into a conditional branch without boxing a JS boolean.
        if pc + 1 < code_len && pc_blocks[pc + 1].is_none() {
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
                    let branch_tgt = if is_backedge {
                        roots.begin(&mut b, pc + 1, proto.code[pc + 1]);
                        b.create_block()
                    } else {
                        tgt
                    };
                    let (fall, fall_is_pc_block) =
                        next_fall_block(&mut b, pc_blocks, pc + 2, code_len);
                    let (when_true, when_false) = if jump_if_true {
                        (branch_tgt, fall)
                    } else {
                        (fall, branch_tgt)
                    };
                    match instr {
                        Instr::Lt { lhs, rhs, .. } => {
                            let h = refs.helper(b.func, Helper::Lt)?;
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_fallback {
                                let cond = emit_cold_cmp(&mut b, ctx_val, a, c, h);
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else if uses_floats {
                                emit_float_cmp_br(
                                    &mut b,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    FloatCC::LessThan,
                                    h,
                                    when_true,
                                    when_false,
                                );
                            } else {
                                emit_int_cmp_br(
                                    &mut b,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    IntCC::SignedLessThan,
                                    h,
                                    when_true,
                                    when_false,
                                );
                            }
                        }
                        Instr::Le { lhs, rhs, .. } => {
                            let h = refs.helper(b.func, Helper::Le)?;
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_fallback {
                                let cond = emit_cold_cmp(&mut b, ctx_val, a, c, h);
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else if uses_floats {
                                emit_float_cmp_br(
                                    &mut b,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    FloatCC::LessThanOrEqual,
                                    h,
                                    when_true,
                                    when_false,
                                );
                            } else {
                                emit_int_cmp_br(
                                    &mut b,
                                    ctx_val,
                                    a,
                                    c,
                                    known.get(lhs),
                                    known.get(rhs),
                                    IntCC::SignedLessThanOrEqual,
                                    h,
                                    when_true,
                                    when_false,
                                );
                            }
                        }
                        Instr::Gt { lhs, rhs, .. } => {
                            let h = refs.helper(b.func, Helper::Lt)?;
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_fallback {
                                let cond = emit_cold_cmp(&mut b, ctx_val, c, a, h);
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else if uses_floats {
                                emit_float_cmp_br(
                                    &mut b,
                                    ctx_val,
                                    c,
                                    a,
                                    known.get(rhs),
                                    known.get(lhs),
                                    FloatCC::LessThan,
                                    h,
                                    when_true,
                                    when_false,
                                );
                            } else {
                                emit_int_cmp_br(
                                    &mut b,
                                    ctx_val,
                                    c,
                                    a,
                                    known.get(rhs),
                                    known.get(lhs),
                                    IntCC::SignedLessThan,
                                    h,
                                    when_true,
                                    when_false,
                                );
                            }
                        }
                        Instr::Ge { lhs, rhs, .. } => {
                            let h = refs.helper(b.func, Helper::Le)?;
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_fallback {
                                let cond = emit_cold_cmp(&mut b, ctx_val, c, a, h);
                                b.ins().brif(cond, when_true, &[], when_false, &[]);
                            } else if uses_floats {
                                emit_float_cmp_br(
                                    &mut b,
                                    ctx_val,
                                    c,
                                    a,
                                    known.get(rhs),
                                    known.get(lhs),
                                    FloatCC::LessThanOrEqual,
                                    h,
                                    when_true,
                                    when_false,
                                );
                            } else {
                                emit_int_cmp_br(
                                    &mut b,
                                    ctx_val,
                                    c,
                                    a,
                                    known.get(rhs),
                                    known.get(lhs),
                                    IntCC::SignedLessThanOrEqual,
                                    h,
                                    when_true,
                                    when_false,
                                );
                            }
                        }
                        Instr::StrictEq { lhs, rhs, .. } => {
                            let h = refs.helper(b.func, Helper::StrictEq)?;
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_fallback {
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
                                    h,
                                    when_true,
                                    when_false,
                                );
                            }
                        }
                        Instr::StrictNe { lhs, rhs, .. } => {
                            let h = refs.helper(b.func, Helper::StrictEq)?;
                            let a = b.use_var(vars[lhs as usize]);
                            let c = b.use_var(vars[rhs as usize]);
                            if cold_fallback {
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
                                    h,
                                    when_false,
                                    when_true,
                                );
                            }
                        }
                        Instr::Not { src, .. } => {
                            let h = refs.helper(b.func, Helper::ToBoolean)?;
                            let a = b.use_var(vars[src as usize]);
                            if cold_fallback {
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
                    pc += 2;
                    continue;
                }
            }
        }

        if cold_fallback || is_backward_jump(pc, instr) || instr_may_run_js_with_known(instr, known)
        {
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
                    ConstValue::Str(_) | ConstValue::BigInt(_) => {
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
            Instr::Move { dst, src } => {
                let v = b.use_var(vars[src as usize]);
                b.def_var(vars[dst as usize], v);
            }
            Instr::GetGlobal { dst, name } => {
                let h = refs.helper(b.func, Helper::GetGlobal)?;
                let name_v = b.ins().iconst(types::I32, name as i64);
                let call = b.ins().call(h, &[ctx_val, name_v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetGlobal { name, src } => {
                let h = refs.helper(b.func, Helper::SetGlobal)?;
                let name_v = b.ins().iconst(types::I32, name as i64);
                let val = b.use_var(vars[src as usize]);
                b.ins().call(h, &[ctx_val, name_v, val]);
            }
            Instr::Add { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Add)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let lk = known.get(lhs);
                let rk = known.get(rhs);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
                } else if lk.is_string() || rk.is_string() {
                    if lk.is_non_object_prim() && rk.is_non_object_prim() {
                        let call = b.ins().call(h, &[ctx_val, a, c]);
                        b.inst_results(call)[0]
                    } else {
                        if !lk.is_non_object_prim() && !rk.is_non_object_prim() {
                            roots.spill_if_object(&mut b, &[a, c]);
                        } else if !lk.is_non_object_prim() {
                            roots.spill_if_object(&mut b, &[a]);
                        } else {
                            roots.spill_if_object(&mut b, &[c]);
                        }
                        let call = b.ins().call(h, &[ctx_val, a, c]);
                        let r = b.inst_results(call)[0];
                        emit_exc_check(&mut b, r, exc_block);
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
                        h,
                        exc_block,
                    )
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
                        h,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::AddIntImm { dst, lhs, imm } => {
                let h = refs.helper(b.func, Helper::Add)?;
                let a = b.use_var(vars[lhs as usize]);
                let lk = known.get(lhs);
                let res = if cold_fallback {
                    let boxed_imm = b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(imm as i32).raw_bits() as i64);
                    emit_cold_binop(&mut b, &roots, ctx_val, a, boxed_imm, h, exc_block)
                } else if lk.is_string() {
                    let boxed_imm = b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(imm as i32).raw_bits() as i64);
                    let call = b.ins().call(h, &[ctx_val, a, boxed_imm]);
                    b.inst_results(call)[0]
                } else if uses_floats {
                    emit_float_arith_imm(
                        &mut b, &roots, ctx_val, a, lk, imm as i32, true, h, exc_block,
                    )
                } else {
                    emit_int_arith_imm(
                        &mut b, &roots, ctx_val, a, lk, imm as i32, true, h, exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Sub { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Sub)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let lk = known.get(lhs);
                let rk = known.get(rhs);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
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
                        h,
                        exc_block,
                    )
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
                        h,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::SubIntImm { dst, lhs, imm } => {
                let h = refs.helper(b.func, Helper::Sub)?;
                let a = b.use_var(vars[lhs as usize]);
                let lk = known.get(lhs);
                let res = if cold_fallback {
                    let boxed_imm = b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(imm as i32).raw_bits() as i64);
                    emit_cold_binop(&mut b, &roots, ctx_val, a, boxed_imm, h, exc_block)
                } else if uses_floats {
                    emit_float_arith_imm(
                        &mut b, &roots, ctx_val, a, lk, imm as i32, false, h, exc_block,
                    )
                } else {
                    emit_int_arith_imm(
                        &mut b, &roots, ctx_val, a, lk, imm as i32, false, h, exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Mul { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Mul)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let lk = known.get(lhs);
                let rk = known.get(rhs);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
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
                        h,
                        exc_block,
                    )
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
                        h,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Div { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Div)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let lk = known.get(lhs);
                let rk = known.get(rhs);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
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
                        h,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Rem { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Rem)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
                } else {
                    emit_int_rem(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        h,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Pow { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Pow)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill_if_object(&mut b, &[a, c]);
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Neg { dst, src } => {
                let h = refs.helper(b.func, Helper::Neg)?;
                let a = b.use_var(vars[src as usize]);
                let res = if uses_floats {
                    emit_float_neg(&mut b, &roots, ctx_val, a, h, exc_block)
                } else {
                    roots.spill_if_object(&mut b, &[a]);
                    let call = b.ins().call(h, &[ctx_val, a]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, exc_block);
                    r
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitNot { dst, src } => {
                let h = refs.helper(b.func, Helper::BitNot)?;
                let a = b.use_var(vars[src as usize]);
                let res = if cold_fallback {
                    emit_cold_unop(&mut b, &roots, ctx_val, a, h, exc_block)
                } else {
                    emit_bitnot_fast(&mut b, &roots, ctx_val, a, h, exc_block)
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitAnd { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::BitAnd)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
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
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitOr { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::BitOr)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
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
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitXor { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::BitXor)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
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
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Shl { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Shl)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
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
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Shr { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Shr)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, a, c, h, exc_block)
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
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ushr { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Ushr)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill_if_object(&mut b, &[a, c]);
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Inc { reg } => {
                let h = refs.helper(b.func, Helper::Inc)?;
                let a = b.use_var(vars[reg as usize]);
                let res = if cold_fallback {
                    emit_cold_unop(&mut b, &roots, ctx_val, a, h, exc_block)
                } else {
                    emit_int_inc_dec(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        known.get(reg),
                        true,
                        h,
                        exc_block,
                    )
                };
                b.def_var(vars[reg as usize], res);
            }
            Instr::Dec { reg } => {
                let h = refs.helper(b.func, Helper::Dec)?;
                let a = b.use_var(vars[reg as usize]);
                let res = if cold_fallback {
                    emit_cold_unop(&mut b, &roots, ctx_val, a, h, exc_block)
                } else {
                    emit_int_inc_dec(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        known.get(reg),
                        false,
                        h,
                        exc_block,
                    )
                };
                b.def_var(vars[reg as usize], res);
            }
            Instr::ToNumber { dst, src } => {
                let h = refs.helper(b.func, Helper::ToNumber)?;
                let a = b.use_var(vars[src as usize]);
                roots.spill_if_object(&mut b, &[a]);
                let call = b.ins().call(h, &[ctx_val, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::ToString { dst, src } => {
                let h = refs.helper(b.func, Helper::ToString)?;
                let a = b.use_var(vars[src as usize]);
                roots.spill_if_object(&mut b, &[a]);
                let call = b.ins().call(h, &[ctx_val, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Not { dst, src } => {
                let h = refs.helper(b.func, Helper::ToBoolean)?;
                let a = b.use_var(vars[src as usize]);
                let truthy = emit_to_bool(&mut b, ctx_val, a, h);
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
                let h = refs.helper(b.func, Helper::StrictEq)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_fallback {
                    emit_cold_cmp(&mut b, ctx_val, a, c, h)
                } else {
                    emit_strict_eq(&mut b, ctx_val, a, c, known.get(lhs), known.get(rhs), h)
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::StrictNe { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::StrictEq)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_fallback {
                    emit_cold_cmp(&mut b, ctx_val, a, c, h)
                } else {
                    emit_strict_eq(&mut b, ctx_val, a, c, known.get(lhs), known.get(rhs), h)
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
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let rv = b.inst_results(call)[0];
                let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
                let res = bool_to_jsval(&mut b, nz);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ne { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Eq)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let rv = b.inst_results(call)[0];
                let eqz = b.ins().icmp_imm_s(IntCC::Equal, rv, 0);
                let res = bool_to_jsval(&mut b, eqz);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Lt { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Lt)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_fallback {
                    emit_cold_cmp(&mut b, ctx_val, a, c, h)
                } else if uses_floats {
                    emit_float_cmp(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::LessThan,
                        h,
                    )
                } else {
                    emit_int_cmp(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedLessThan,
                        h,
                    )
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Le { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Le)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_fallback {
                    emit_cold_cmp(&mut b, ctx_val, a, c, h)
                } else if uses_floats {
                    emit_float_cmp(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::LessThanOrEqual,
                        h,
                    )
                } else {
                    emit_int_cmp(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedLessThanOrEqual,
                        h,
                    )
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Gt { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Lt)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_fallback {
                    emit_cold_cmp(&mut b, ctx_val, c, a, h)
                } else if uses_floats {
                    emit_float_cmp(
                        &mut b,
                        ctx_val,
                        c,
                        a,
                        known.get(rhs),
                        known.get(lhs),
                        FloatCC::LessThan,
                        h,
                    )
                } else {
                    emit_int_cmp(
                        &mut b,
                        ctx_val,
                        c,
                        a,
                        known.get(rhs),
                        known.get(lhs),
                        IntCC::SignedLessThan,
                        h,
                    )
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ge { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::Le)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if cold_fallback {
                    emit_cold_cmp(&mut b, ctx_val, c, a, h)
                } else if uses_floats {
                    emit_float_cmp(
                        &mut b,
                        ctx_val,
                        c,
                        a,
                        known.get(rhs),
                        known.get(lhs),
                        FloatCC::LessThanOrEqual,
                        h,
                    )
                } else {
                    emit_int_cmp(
                        &mut b,
                        ctx_val,
                        c,
                        a,
                        known.get(rhs),
                        known.get(lhs),
                        IntCC::SignedLessThanOrEqual,
                        h,
                    )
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
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                let h = refs.helper(b.func, Helper::InstanceOf)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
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
                emit_to_bool_br(&mut b, ctx_val, v, h, fall, branch_tgt);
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
                emit_to_bool_br(&mut b, ctx_val, v, h, branch_tgt, fall);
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
                let h = refs.helper(b.func, Helper::Lt)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                if cold_fallback {
                    let cond = emit_cold_cmp(&mut b, ctx_val, a, c, h);
                    b.ins().brif(cond, fall, &[], branch_tgt, &[]);
                } else if uses_floats {
                    emit_float_cmp_br(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::LessThan,
                        h,
                        fall,
                        branch_tgt,
                    );
                } else {
                    emit_int_cmp_br(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedLessThan,
                        h,
                        fall,
                        branch_tgt,
                    );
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
                let h = refs.helper(b.func, Helper::Le)?;
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                if uses_floats {
                    emit_float_cmp_br(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        FloatCC::LessThanOrEqual,
                        h,
                        fall,
                        branch_tgt,
                    );
                } else {
                    emit_int_cmp_br(
                        &mut b,
                        ctx_val,
                        a,
                        c,
                        known.get(lhs),
                        known.get(rhs),
                        IntCC::SignedLessThanOrEqual,
                        h,
                        fall,
                        branch_tgt,
                    );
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
                let h = refs.helper(b.func, Helper::Lt)?;
                let a = b.use_var(vars[lhs as usize]);
                let tgt = pc_blocks[target as usize].unwrap();
                let is_backedge = target as usize <= pc;
                let branch_tgt = if is_backedge { b.create_block() } else { tgt };
                let (fall, fall_is_pc_block) = next_fall_block(&mut b, pc_blocks, pc + 1, code_len);
                if cold_fallback {
                    let boxed_imm = b
                        .ins()
                        .iconst(types::I64, JsValue::from_i32(imm as i32).raw_bits() as i64);
                    let cond = emit_cold_cmp(&mut b, ctx_val, a, boxed_imm, h);
                    b.ins().brif(cond, fall, &[], branch_tgt, &[]);
                } else if uses_floats {
                    emit_float_lt_imm_br(
                        &mut b,
                        ctx_val,
                        a,
                        known.get(lhs),
                        imm as i32,
                        h,
                        fall,
                        branch_tgt,
                    );
                } else {
                    emit_int_lt_imm_br(
                        &mut b,
                        ctx_val,
                        a,
                        known.get(lhs),
                        imm as i32,
                        h,
                        fall,
                        branch_tgt,
                    );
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
                let h = refs.helper(b.func, Helper::NewObject)?;
                let cap_v = b.ins().iconst(types::I32, cap as i64);
                let call = b.ins().call(h, &[ctx_val, cap_v]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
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
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::ObjectSpread { obj, src } => {
                let h = refs.helper(b.func, Helper::ObjectSpread)?;
                let o = b.use_var(vars[obj as usize]);
                let s = b.use_var(vars[src as usize]);
                let call = b.ins().call(h, &[ctx_val, o, s]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::GetProp { dst, obj, key, ic } => {
                let h = refs.helper(b.func, Helper::GetProp)?;
                let o = b.use_var(vars[obj as usize]);
                let res = if !cold_fallback
                    && has_loop
                    && compiled.strings.get(key as usize).map(String::as_str) == Some("length")
                {
                    emit_get_length_inline(
                        &mut b,
                        &roots,
                        ctx_val,
                        o,
                        key,
                        proto_id,
                        ic,
                        fast_arrays_offset,
                        ptr_ty,
                        h,
                        exc_block,
                    )
                } else if cold_fallback || known.get(obj).is_non_object_tag() {
                    let k = b.ins().iconst(types::I32, key as i64);
                    let p = b.ins().iconst(types::I32, proto_id as i64);
                    let ic_v = b.ins().iconst(types::I32, ic as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k, p, ic_v]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, exc_block);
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
                        h,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetProp { obj, key, val, ic } => {
                let h = refs.helper(b.func, Helper::SetProp)?;
                let o = b.use_var(vars[obj as usize]);
                let v = b.use_var(vars[val as usize]);
                if cold_fallback || known.get(obj).is_non_object_tag() {
                    let k = b.ins().iconst(types::I32, key as i64);
                    let p = b.ins().iconst(types::I32, proto_id as i64);
                    let ic_v = b.ins().iconst(types::I32, ic as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k, v, p, ic_v]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, exc_block);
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
                        h,
                        exc_block,
                    );
                }
            }
            Instr::GetElem { dst, obj, key } => {
                let h = refs.helper(b.func, Helper::GetElem)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let res = if cold_fallback {
                    emit_cold_binop(&mut b, &roots, ctx_val, o, k, h, exc_block)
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
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetElem { obj, key, val } => {
                let h = refs.helper(b.func, Helper::SetElem)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let v = b.use_var(vars[val as usize]);
                if cold_fallback {
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, o, k, v]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, exc_block);
                } else {
                    emit_set_elem_inline(
                        &mut b,
                        &roots,
                        ctx_val,
                        o,
                        k,
                        v,
                        known.get(obj),
                        known.get(key),
                        fast_arrays_offset,
                        ptr_ty,
                        h,
                        exc_block,
                    );
                }
            }
            Instr::DefineOwnProp { obj, key, val } => {
                let h = refs.helper(b.func, Helper::DefineOwnProp)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.ins().iconst(types::I32, i64::from(key));
                let v = b.use_var(vars[val as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, o, k, v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::DefineDataProp { obj, key, val } => {
                let h = refs.helper(b.func, Helper::DefineDataProp)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let v = b.use_var(vars[val as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, o, k, v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::DeleteElem { dst, obj, key } => {
                let h = refs.helper(b.func, Helper::DeleteElem)?;
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, o, k]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::ObjectKeys { dst, obj } => {
                let h = refs.helper(b.func, Helper::ObjectKeys)?;
                let o = b.use_var(vars[obj as usize]);
                let call = b.ins().call(h, &[ctx_val, o]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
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
                let target_arity = compiled.functions[target_proto as usize].arity;
                if argc <= target_arity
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
                    emit_exc_check(&mut b, res, exc_block);
                    b.def_var(vars[dst as usize], res);
                } else {
                    let h = refs.helper(b.func, Helper::CallKnown)?;
                    let ptr = store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                    let pid = b.ins().iconst(types::I32, target_proto as i64);
                    let cnt = b.ins().iconst(types::I32, argc as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h, &[ctx_val, pid, ptr, cnt]);
                    let res = b.inst_results(call)[0];
                    emit_exc_check(&mut b, res, exc_block);
                    b.def_var(vars[dst as usize], res);
                }
            }
            Instr::Call {
                dst,
                callee,
                args_start,
                argc,
            } => {
                let h = refs.helper(b.func, Helper::Call)?;
                let c = b.use_var(vars[callee as usize]);
                let ptr = store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                let cnt = b.ins().iconst(types::I32, argc as i64);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, c, ptr, cnt]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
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
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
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
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Construct {
                dst,
                callee,
                args_start,
                argc,
            } => {
                let h = refs.helper(b.func, Helper::Construct)?;
                let c = b.use_var(vars[callee as usize]);
                let ptr = store_args_to_slot(&mut b, args_slot, vars, args_start, argc, ptr_ty);
                let cnt = b.ins().iconst(types::I32, argc as i64);
                roots.spill(&mut b);
                let call = b.ins().call(h, &[ctx_val, c, ptr, cnt]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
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
            Instr::GetUpval { .. }
            | Instr::SetUpval { .. }
            | Instr::GetLocalCell { .. }
            | Instr::SetLocalCell { .. }
            | Instr::GetGlobalOrUndef { .. }
            | Instr::ReboxLocalCell { .. }
            | Instr::LoadNewTarget { .. }
            | Instr::LoadArguments { .. }
            | Instr::FreezeObject { .. }
            | Instr::GetTemplateObject { .. }
            | Instr::ToPropKey { .. }
            | Instr::SetHomeObject { .. }
            | Instr::SetSuperCtor { .. }
            | Instr::SetFieldInit { .. }
            | Instr::SuperCall { .. }
            | Instr::GetSuperProp { .. }
            | Instr::GetSuperElem { .. }
            | Instr::AllocPrivateBrand { .. }
            | Instr::DefinePrivate { .. }
            | Instr::GetPrivate { .. }
            | Instr::SetPrivate { .. }
            | Instr::HasPrivate { .. }
            | Instr::PushWith { .. }
            | Instr::PopWith
            | Instr::GetWithVar { .. }
            | Instr::SetWithVar { .. }
            | Instr::Dispose { .. }
            | Instr::MakeSuppressedError { .. }
            | Instr::ThrowTypeError { .. }
            | Instr::CallWithThis { .. }
            | Instr::GetIterator { .. }
            | Instr::IterStep { .. }
            | Instr::IterClose { .. }
            | Instr::Yield { .. }
            | Instr::Await { .. }
            | Instr::NewRegExp { .. }
            | Instr::ImportModule { .. }
            | Instr::DynamicImport { .. }
            | Instr::LoadImportMeta { .. }
            | Instr::ExportBinding { .. }
            | Instr::ReexportBinding { .. }
            | Instr::ExportStar { .. } => {
                unreachable!("VM-only instructions excluded by is_native_eligible")
            }
            Instr::Nop => {}
        }
        if !cold_fallback {
            known.step(instr, &compiled.constants);
        }
        pc += 1;
    }

    if !terminated {
        let u = b
            .ins()
            .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64);
        roots.unlink(&mut b, ctx_val);
        b.ins().return_(&[u]);
    }

    b.switch_to_block(exc_block);
    roots.unlink(&mut b, ctx_val);
    let exc_val = b.ins().iconst(types::I64, EXCEPTION_SENTINEL as i64);
    b.ins().return_(&[exc_val]);

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
    Ok(())
}

/// Polls `alloc_since_gc >= gc_threshold` on a loop back-edge, spilling live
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
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    let check_shape_blk = b.create_block();
    let hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let obj_tag = b.ins().band_imm_s(obj, TAG_MASK as i64);
    let is_obj = b.ins().icmp_imm_s(IntCC::Equal, obj_tag, OBJECT_TAG as i64);
    b.ins().brif(is_obj, check_shape_blk, &[], slow_blk, &[]);

    b.switch_to_block(check_shape_blk);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_size = core::mem::size_of::<FastObjectView>() as i64;
    let obj_idx32 = b.ins().ireduce(types::I32, obj);
    let obj_idx = b.ins().uextend(ptr_ty, obj_idx32);
    let obj_off = b.ins().imul_imm_s(obj_idx, view_size);
    let objs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_objects_offset);
    let view_ptr = b.ins().iadd(objs_base, obj_off);

    let ic_shape = b.ins().load(
        types::I32,
        MachMemFlags::trusted(),
        fn_ics_ptr,
        (ic as i32) * 8,
    );
    let hit = if cfg!(target_endian = "little") {
        // `FastObjectView` lays out `shape_id: u32` then `flags: u32` at `ptr_bytes`.
        // One 64-bit load + compare verifies `shape_id == ic_shape && flags == 0` in 1 op.
        let shape_and_flags =
            b.ins()
                .load(types::I64, MachMemFlags::trusted(), view_ptr, ptr_bytes);
        let expected = b.ins().uextend(types::I64, ic_shape);
        b.ins().icmp(IntCC::Equal, shape_and_flags, expected)
    } else {
        let obj_shape = b
            .ins()
            .load(types::I32, MachMemFlags::trusted(), view_ptr, ptr_bytes);
        let obj_flags = b
            .ins()
            .load(types::I32, MachMemFlags::trusted(), view_ptr, ptr_bytes + 4);
        let shape_eq = b.ins().icmp(IntCC::Equal, obj_shape, ic_shape);
        let not_dict = b.ins().icmp_imm_s(IntCC::Equal, obj_flags, 0);
        b.ins().band(shape_eq, not_dict)
    };
    b.ins().brif(hit, hit_blk, &[], slow_blk, &[]);

    b.switch_to_block(hit_blk);
    let slots_ptr = b.ins().load(ptr_ty, MachMemFlags::trusted(), view_ptr, 0);
    let ic_slot = b.ins().load(
        types::I32,
        MachMemFlags::trusted(),
        fn_ics_ptr,
        (ic as i32) * 8 + 4,
    );
    let slot_ext = b.ins().uextend(ptr_ty, ic_slot);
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
    slow_fn: FuncRef,
    exc_block: Block,
) {
    let check_shape_blk = b.create_block();
    let hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();

    let obj_tag = b.ins().band_imm_s(obj, TAG_MASK as i64);
    let is_obj = b.ins().icmp_imm_s(IntCC::Equal, obj_tag, OBJECT_TAG as i64);
    b.ins().brif(is_obj, check_shape_blk, &[], slow_blk, &[]);

    b.switch_to_block(check_shape_blk);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_size = core::mem::size_of::<FastObjectView>() as i64;
    let obj_idx32 = b.ins().ireduce(types::I32, obj);
    let obj_idx = b.ins().uextend(ptr_ty, obj_idx32);
    let obj_off = b.ins().imul_imm_s(obj_idx, view_size);
    let objs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_objects_offset);
    let view_ptr = b.ins().iadd(objs_base, obj_off);

    let ic_shape = b.ins().load(
        types::I32,
        MachMemFlags::trusted(),
        fn_ics_ptr,
        (ic as i32) * 8,
    );
    let hit = if cfg!(target_endian = "little") {
        let shape_and_flags =
            b.ins()
                .load(types::I64, MachMemFlags::trusted(), view_ptr, ptr_bytes);
        let expected = b.ins().uextend(types::I64, ic_shape);
        b.ins().icmp(IntCC::Equal, shape_and_flags, expected)
    } else {
        let obj_shape = b
            .ins()
            .load(types::I32, MachMemFlags::trusted(), view_ptr, ptr_bytes);
        let obj_flags = b
            .ins()
            .load(types::I32, MachMemFlags::trusted(), view_ptr, ptr_bytes + 4);
        let shape_eq = b.ins().icmp(IntCC::Equal, obj_shape, ic_shape);
        let mutable_shape = b.ins().icmp_imm_s(IntCC::Equal, obj_flags, 0);
        b.ins().band(shape_eq, mutable_shape)
    };
    b.ins().brif(hit, hit_blk, &[], slow_blk, &[]);

    b.switch_to_block(hit_blk);
    let slots_ptr = b.ins().load(ptr_ty, MachMemFlags::trusted(), view_ptr, 0);
    let ic_slot = b.ins().load(
        types::I32,
        MachMemFlags::trusted(),
        fn_ics_ptr,
        (ic as i32) * 8 + 4,
    );
    let slot_ext = b.ins().uextend(ptr_ty, ic_slot);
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
    key: u32,
    proto_id: u32,
    ic: u32,
    fast_arrays_offset: i32,
    ptr_ty: types::Type,
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    let arr_blk = b.create_block();
    let arr_hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let arr_idx64 = b.ins().bxor_imm_s(obj, ARRAY_TAG as i64);
    let arr_hi = b.ins().ushr_imm_s(arr_idx64, 32);
    let is_arr = b.ins().icmp_imm_s(IntCC::Equal, arr_hi, 0);
    b.ins().brif(is_arr, arr_blk, &[], slow_blk, &[]);

    b.switch_to_block(arr_blk);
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
    b.ins().brif(valid_view, arr_hit_blk, &[], slow_blk, &[]);

    b.switch_to_block(arr_hit_blk);
    let boxed_len = b.ins().bor_imm_s(len64, INT_TAG as i64);
    b.ins().jump(merge_blk, &[boxed_len.into()]);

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
    exc_block: Block,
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
    b.ins().jump(merge_blk, &[val.into()]);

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
    obj_k: KnownVal,
    key_k: KnownVal,
    fast_arrays_offset: i32,
    ptr_ty: types::Type,
    slow_fn: FuncRef,
    exc_block: Block,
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
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, obj, key, val]);
    let res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, res, exc_block, merge_blk, &[]);

    b.switch_to_block(merge_blk);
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

#[inline]
fn emit_is_i32(b: &mut FunctionBuilder<'_>, val: Value) -> Value {
    let tag = b.ins().band_imm_s(val, TAG_MASK as i64);
    b.ins().icmp_imm_s(IntCC::Equal, tag, INT_TAG as i64)
}

#[inline]
fn emit_both_i32(b: &mut FunctionBuilder<'_>, a: Value, c: Value) -> Value {
    let ta = b.ins().band_imm_s(a, TAG_MASK as i64);
    let tc = b.ins().band_imm_s(c, TAG_MASK as i64);
    let a_ok = b.ins().icmp_imm_s(IntCC::Equal, ta, INT_TAG as i64);
    let c_ok = b.ins().icmp_imm_s(IntCC::Equal, tc, INT_TAG as i64);
    b.ins().band(a_ok, c_ok)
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
fn emit_exc_check(b: &mut FunctionBuilder<'_>, val: Value, exc_block: Block) {
    let is_exc = b
        .ins()
        .icmp_imm_s(IntCC::Equal, val, EXCEPTION_SENTINEL as i64);
    let ok_block = b.create_block();
    b.ins().brif(is_exc, exc_block, &[], ok_block, &[]);
    b.switch_to_block(ok_block);
}

#[inline]
fn emit_exc_check_or_jump(
    b: &mut FunctionBuilder<'_>,
    val: Value,
    exc_block: Block,
    next_block: Block,
    next_args: &[BlockArg],
) {
    let is_exc = b
        .ins()
        .icmp_imm_s(IntCC::Equal, val, EXCEPTION_SENTINEL as i64);
    b.ins().brif(is_exc, exc_block, &[], next_block, next_args);
}

#[inline]
fn emit_cold_binop(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    slow_fn: FuncRef,
    exc_block: Block,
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
    exc_block: Block,
) -> Value {
    roots.spill(b);
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let res = b.inst_results(call)[0];
    emit_exc_check(b, res, exc_block);
    res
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
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    if ak.is_number() && ck.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = emit_number_to_f64(b, c);
        let rf = match op {
            FloatArithOp::Add => b.ins().fadd(af, cf),
            FloatArithOp::Sub => b.ins().fsub(af, cf),
            FloatArithOp::Mul => b.ins().fmul(af, cf),
            FloatArithOp::Div => b.ins().fdiv(af, cf),
        };
        return emit_box_f64(b, rf);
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
    if !(ak.is_non_object_prim() && ck.is_non_object_prim()) {
        if matches!(op, FloatArithOp::Add) {
            roots.spill_if_object(b, &[a, c]);
        } else {
            roots.spill(b);
        }
    }
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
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
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    if ak.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = b.ins().f64const(f64::from(imm));
        let rf = if is_add {
            b.ins().fadd(af, cf)
        } else {
            b.ins().fsub(af, cf)
        };
        return emit_box_f64(b, rf);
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
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    if !ak.is_non_object_prim() {
        if is_add {
            roots.spill_if_object(b, &[a]);
        } else {
            roots.spill(b);
        }
    }
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_float_neg(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    slow_fn: FuncRef,
    exc_block: Block,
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

#[allow(clippy::too_many_arguments)]
fn emit_int_rem(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    let safe_const_divisor = ck.const_i32().is_some_and(|v| v != 0 && v != -1);

    if safe_const_divisor && ak.is_i32() {
        let ai = b.ins().ireduce(types::I32, a);
        let ci = b.ins().ireduce(types::I32, c);
        let rem = b.ins().srem(ai, ci);
        let rem_zero = b.ins().icmp_imm_s(IntCC::Equal, rem, 0);
        let a_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ai, 0);
        let neg_zero = b.ins().band(rem_zero, a_neg);
        let boxed = emit_box_i32(b, rem);
        let neg_zero_bits = b
            .ins()
            .iconst(types::I64, JsValue::from_f64(-0.0).raw_bits() as i64);
        return b.ins().select(neg_zero, neg_zero_bits, boxed);
    }

    let div_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    if safe_const_divisor {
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
    let ci = b.ins().ireduce(types::I32, c);
    let rem = b.ins().srem(ai, ci);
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
    b.block_params(merge_blk)[0]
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
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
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
    let ok_blk = b.create_block();
    let ovf_blk = b.create_block();
    b.set_cold_block(ovf_blk);
    b.ins().brif(ovf, ovf_blk, &[], ok_blk, &[]);

    b.switch_to_block(ok_blk);
    let boxed = emit_box_i32(b, res_i32);
    b.ins().jump(merge_blk, &[boxed.into()]);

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

    if let Some(slow_blk) = slow_blk {
        b.switch_to_block(slow_blk);
        if !(ak.is_non_object_prim() && ck.is_non_object_prim()) {
            if matches!(op, IntArithOp::Add) {
                roots.spill_if_object(b, &[a, c]);
            } else {
                roots.spill(b);
            }
        }
        let call = b.ins().call(slow_fn, &[ctx, a, c]);
        let slow_res = b.inst_results(call)[0];
        if ak.is_number() && ck.is_number() {
            b.ins().jump(merge_blk, &[slow_res.into()]);
        } else {
            emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);
        }
    }

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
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
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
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
    let ok_blk = b.create_block();
    let ovf_blk = b.create_block();
    b.set_cold_block(ovf_blk);
    b.ins().brif(ovf, ovf_blk, &[], ok_blk, &[]);

    b.switch_to_block(ok_blk);
    let boxed = emit_box_i32(b, res_i32);
    b.ins().jump(merge_blk, &[boxed.into()]);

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

    if let Some(slow_blk) = slow_blk {
        b.switch_to_block(slow_blk);
        let boxed_imm = b
            .ins()
            .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
        if !ak.is_non_object_prim() {
            if is_add {
                roots.spill_if_object(b, &[a]);
            } else {
                roots.spill(b);
            }
        }
        let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
        let slow_res = b.inst_results(call)[0];
        if ak.is_number() {
            b.ins().jump(merge_blk, &[slow_res.into()]);
        } else {
            emit_exc_check_or_jump(b, slow_res, exc_block, merge_blk, &[slow_res.into()]);
        }
    }

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_int_inc_dec(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame<'_>,
    ctx: Value,
    a: Value,
    ak: KnownVal,
    is_inc: bool,
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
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
    let one = b.ins().iconst(types::I32, 1);
    let (res_i32, ovf) = if is_inc {
        b.ins().sadd_overflow(ai, one)
    } else {
        b.ins().ssub_overflow(ai, one)
    };
    let ok_blk = b.create_block();
    let ovf_blk = b.create_block();
    b.set_cold_block(ovf_blk);
    b.ins().brif(ovf, ovf_blk, &[], ok_blk, &[]);

    b.switch_to_block(ok_blk);
    let boxed = emit_box_i32(b, res_i32);
    b.ins().jump(merge_blk, &[boxed.into()]);

    // Inline f64 promotion on i32 overflow without a C call.
    b.switch_to_block(ovf_blk);
    let af = b.ins().fcvt_from_sint(types::F64, ai);
    let cf = b.ins().fcvt_from_sint(types::F64, one);
    let rf = if is_inc {
        b.ins().fadd(af, cf)
    } else {
        b.ins().fsub(af, cf)
    };
    let f_bits = b.ins().bitcast(types::I64, MachMemFlags::new(), rf);
    b.ins().jump(merge_blk, &[f_bits.into()]);

    if let Some(slow_blk) = slow_blk {
        b.switch_to_block(slow_blk);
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
    }

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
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
    exc_block: Block,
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
    exc_block: Block,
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
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    fcc: FloatCC,
    slow_fn: FuncRef,
) -> Value {
    if ak.is_number() && ck.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = emit_number_to_f64(b, c);
        return b.ins().fcmp(fcc, af, cf);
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
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_float_cmp_br(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    fcc: FloatCC,
    slow_fn: FuncRef,
    true_blk: Block,
    false_blk: Block,
) {
    if ak.is_number() && ck.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = emit_number_to_f64(b, c);
        let cmp = b.ins().fcmp(fcc, af, cf);
        b.ins().brif(cmp, true_blk, &[], false_blk, &[]);
        return;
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
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
}

#[allow(clippy::too_many_arguments)]
fn emit_float_lt_imm_br(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    ak: KnownVal,
    imm: i32,
    slow_fn: FuncRef,
    true_blk: Block,
    false_blk: Block,
) {
    if ak.is_number() {
        let af = emit_number_to_f64(b, a);
        let cf = b.ins().f64const(f64::from(imm));
        let cmp = b.ins().fcmp(FloatCC::LessThan, af, cf);
        b.ins().brif(cmp, true_blk, &[], false_blk, &[]);
        return;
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
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
}

#[allow(clippy::too_many_arguments)]
fn emit_int_cmp(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    cc: IntCC,
    slow_fn: FuncRef,
) -> Value {
    if ak.is_i32() && ck.is_i32() {
        let ai = b.ins().ireduce(types::I32, a);
        let ci = b.ins().ireduce(types::I32, c);
        return b.ins().icmp(cc, ai, ci);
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
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_int_cmp_br(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    cc: IntCC,
    slow_fn: FuncRef,
    true_blk: Block,
    false_blk: Block,
) {
    if ak.is_i32() && ck.is_i32() {
        let ai = b.ins().ireduce(types::I32, a);
        let ci = b.ins().ireduce(types::I32, c);
        let cmp = b.ins().icmp(cc, ai, ci);
        b.ins().brif(cmp, true_blk, &[], false_blk, &[]);
        return;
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
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
}

#[allow(clippy::too_many_arguments)]
fn emit_int_lt_imm_br(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    ak: KnownVal,
    imm: i32,
    slow_fn: FuncRef,
    true_blk: Block,
    false_blk: Block,
) {
    if ak.is_i32() {
        let ai = b.ins().ireduce(types::I32, a);
        let cmp = b.ins().icmp_imm_s(IntCC::SignedLessThan, ai, imm as i64);
        b.ins().brif(cmp, true_blk, &[], false_blk, &[]);
        return;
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
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
}

#[allow(clippy::too_many_arguments)]
fn emit_strict_eq(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    slow_fn: FuncRef,
) -> Value {
    if ak.is_i32() && ck.is_i32() {
        return b.ins().icmp(IntCC::Equal, a, c);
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
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_strict_eq_br(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    ak: KnownVal,
    ck: KnownVal,
    slow_fn: FuncRef,
    true_blk: Block,
    false_blk: Block,
) {
    if ak.is_i32() && ck.is_i32() {
        let eq = b.ins().icmp(IntCC::Equal, a, c);
        b.ins().brif(eq, true_blk, &[], false_blk, &[]);
        return;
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
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().brif(nz, true_blk, &[], false_blk, &[]);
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
