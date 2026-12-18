//! Cranelift IR lowering from SJE register bytecode to native machine code,
//! including inline array/shape-IC fast paths and unboxed `i32` specialization
//! for pure numeric functions.

use std::{cell::RefCell, collections::BTreeMap};

use cranelift_codegen::{
    Context,
    ir::{
        AbiParam, Block, FuncRef, InstBuilder, MachMemFlags, StackSlot, StackSlotData,
        StackSlotKind, Value,
        condcodes::{FloatCC, IntCC},
        types,
    },
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{FuncId as ClFuncId, Linkage, Module};
use sje_compiler::{CompiledModule, ConstValue, FunctionProto, Instr};
use sje_runtime::{FastArrayView, FastObjectView, NativeRootFrame, ShapeIc};
use sje_value::{
    ARRAY_TAG, BIGINT_TAG, CANONICAL_NAN_BITS, ERROR_TAG, FUNCTION_TAG, INT_TAG, JsValue, MAP_TAG,
    NATIVE_FN_TAG, OBJECT_TAG, SET_TAG, SPECIAL_TAG, STRING_TAG, SYMBOL_TAG, TAG_MASK,
};

use crate::{
    liveness::{self, RegSet},
    rt_helpers::{AotContext, EXCEPTION_SENTINEL},
};

/// Maximum fixed parameter count for direct-register native ABI.
pub const MAX_DIRECT_ARITY: u16 = 4;

/// Sentinel returned by unboxed `i32` specialized twins to trigger fallback
/// into the general NaN-boxed function body on integer overflow or `-0.0`.
const I32_DEOPT_SENTINEL: i64 = i64::MIN;

// Compile-time layout assertions guaranteeing Cranelift's hardcoded struct offsets.
const _: () = {
    assert!(core::mem::size_of::<ShapeIc>() == 8);
    assert!(core::mem::offset_of!(ShapeIc, shape_id) == 0);
    assert!(core::mem::offset_of!(ShapeIc, slot) == 4);
    assert!(core::mem::offset_of!(FastArrayView, data) == 0);
    assert!(core::mem::offset_of!(FastArrayView, len) == core::mem::size_of::<usize>());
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

/// GC root frame of one activation of a NaN-boxed native function.
///
/// The garbage collector cannot see values in Cranelift variables. Before each
/// runtime call that can run JavaScript, and so collect garbage, the function
/// stores `this` and the registers that the call reads or that are live after
/// it into this [`NativeRootFrame`]. Value slot `0` holds `this`, and the
/// registers fill the next slots in ascending order. Calls that cannot run
/// JavaScript do not store the registers.
struct RootFrame {
    slot: StackSlot,
    vars: Vec<Variable>,
    ptr_ty: types::Type,
    head_offset: i32,
    /// `false` when no instruction can run JavaScript, so the frame is not linked.
    enabled: bool,
    /// Registers to root for a runtime call made by each instruction.
    call_roots: Vec<RegSet>,
    /// Values of the registers to root for the instruction being lowered.
    ///
    /// [`RootFrame::begin`] reads them in the block where the instruction
    /// starts. Reading them again in each slow-path block would add a block
    /// parameter per register to that block.
    values: RefCell<Vec<Value>>,
}

impl RootFrame {
    const HEADER: i32 = core::mem::size_of::<NativeRootFrame>() as i32;
    const PREV: i32 = core::mem::offset_of!(NativeRootFrame, prev) as i32;
    const LEN: i32 = core::mem::offset_of!(NativeRootFrame, len) as i32;

    fn new(
        b: &mut FunctionBuilder<'_>,
        proto: &FunctionProto,
        vars: &[Variable],
        ptr_ty: types::Type,
    ) -> Self {
        let enabled = proto.code.iter().any(|&instr| may_run_js(instr));
        let size = Self::HEADER as u32 + (1 + vars.len() as u32) * 8;
        let slot =
            b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, size, 3));
        Self {
            slot,
            vars: vars.to_vec(),
            ptr_ty,
            head_offset: 7 * ptr_ty.bytes() as i32,
            enabled,
            call_roots: if enabled {
                liveness::call_roots(proto)
            } else {
                Vec::new()
            },
            values: RefCell::new(Vec::new()),
        }
    }

    /// Pushes the frame onto the heap's root frame list, with only `this` rooted.
    fn link(&self, b: &mut FunctionBuilder<'_>, ctx: Value, this_val: Value) {
        if !self.enabled {
            return;
        }
        let ptr_ty = self.ptr_ty;
        let head = b
            .ins()
            .load(ptr_ty, MachMemFlags::trusted(), ctx, self.head_offset);
        let prev = b.ins().load(ptr_ty, MachMemFlags::trusted(), head, 0);
        b.ins().stack_store(ptr_ty, prev, self.slot, Self::PREV);
        b.ins()
            .stack_store(ptr_ty, this_val, self.slot, Self::HEADER);
        let len = b.ins().iconst(ptr_ty, 1);
        b.ins().stack_store(ptr_ty, len, self.slot, Self::LEN);
        let addr = b.ins().stack_addr(ptr_ty, self.slot, 0);
        b.ins().store(MachMemFlags::trusted(), addr, head, 0);
    }

    /// Pops the frame from the heap's root frame list. Emit before every return.
    fn unlink(&self, b: &mut FunctionBuilder<'_>, ctx: Value) {
        if !self.enabled {
            return;
        }
        let ptr_ty = self.ptr_ty;
        let head = b
            .ins()
            .load(ptr_ty, MachMemFlags::trusted(), ctx, self.head_offset);
        let prev = b.ins().stack_load(ptr_ty, ptr_ty, self.slot, Self::PREV);
        b.ins().store(MachMemFlags::trusted(), prev, head, 0);
    }

    /// Reads the registers that runtime calls of the instruction at `pc` root.
    /// Call at the start of each instruction.
    fn begin(&self, b: &mut FunctionBuilder<'_>, pc: usize, instr: Instr) {
        let mut values = self.values.borrow_mut();
        values.clear();
        if self.enabled && may_run_js(instr) {
            for r in self.call_roots[pc].iter(self.vars.len()) {
                values.push(b.use_var(self.vars[r]));
            }
        }
    }

    /// Stores the registers to root for the current instruction into the
    /// frame. Emit before each runtime call that can run JavaScript.
    fn spill(&self, b: &mut FunctionBuilder<'_>) {
        debug_assert!(self.enabled, "spill in a function without a root frame");
        if self.values.borrow().is_empty() {
            // The frame holds only `this` and values of earlier spills, which
            // stay valid because every collection marks them.
            return;
        }
        let ptr_ty = self.ptr_ty;
        let frame = b.ins().stack_addr(ptr_ty, self.slot, 0);
        let mut count = 1;
        for &v in self.values.borrow().iter() {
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

/// Returns `true` if `proto` is a pure integer-only function (no side effects,
/// no heap allocation, no external calls other than self-recursion) eligible for
/// an unboxed `i32` native fast-path twin with overflow deoptimization fallback.
pub fn is_pure_int_eligible(module: &CompiledModule, proto_id: u32, proto: &FunctionProto) -> bool {
    if proto_id == 0 || !is_native_eligible(module, proto) || proto.arity == 0 {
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

/// Builds a host-optimized Cranelift ISA with speed optimizations enabled.
///
/// `cranelift-jit` only permits `is_pic = true` on `x86_64` (to use
/// GOT-relative loads beyond ±2 GiB) and requires `is_pic = false` on other
/// architectures such as `aarch64`. Relocatable object emission (`ObjectModule`)
/// uses `is_pic = true`.
pub fn build_host_isa(
    is_pic: bool,
) -> Result<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>, String> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| e.to_string())?;
    flag_builder
        .set("is_pic", if is_pic { "true" } else { "false" })
        .map_err(|e| e.to_string())?;
    let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
    isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| e.to_string())
}

struct HelperIds {
    add: ClFuncId,
    sub: ClFuncId,
    mul: ClFuncId,
    div: ClFuncId,
    rem: ClFuncId,
    pow: ClFuncId,
    neg: ClFuncId,
    bit_not: ClFuncId,
    bit_and: ClFuncId,
    bit_or: ClFuncId,
    bit_xor: ClFuncId,
    shl: ClFuncId,
    shr: ClFuncId,
    ushr: ClFuncId,
    inc: ClFuncId,
    dec: ClFuncId,
    to_number: ClFuncId,
    to_string: ClFuncId,
    to_boolean: ClFuncId,
    r#typeof: ClFuncId,
    strict_eq: ClFuncId,
    eq: ClFuncId,
    lt: ClFuncId,
    le: ClFuncId,
    r#in: ClFuncId,
    instanceof: ClFuncId,
    get_global: ClFuncId,
    set_global: ClFuncId,
    new_object: ClFuncId,
    new_array: ClFuncId,
    array_push: ClFuncId,
    array_spread: ClFuncId,
    object_spread: ClFuncId,
    get_prop: ClFuncId,
    set_prop: ClFuncId,
    get_elem: ClFuncId,
    set_elem: ClFuncId,
    define_own_prop: ClFuncId,
    define_data_prop: ClFuncId,
    delete_elem: ClFuncId,
    object_keys: ClFuncId,
    set_proto: ClFuncId,
    define_accessor: ClFuncId,
    make_closure: ClFuncId,
    call: ClFuncId,
    call_method: ClFuncId,
    call_known: ClFuncId,
    call_spread: ClFuncId,
    construct: ClFuncId,
    throw: ClFuncId,
}

fn declare_helpers<M: Module>(module: &mut M, ptr_ty: types::Type) -> Result<HelperIds, String> {
    let decl = |m: &mut M,
                name: &str,
                params: &[types::Type],
                ret: Option<types::Type>|
     -> Result<ClFuncId, String> {
        let mut sig = m.make_signature();
        for &p in params {
            sig.params.push(AbiParam::new(p));
        }
        if let Some(r) = ret {
            sig.returns.push(AbiParam::new(r));
        }
        m.declare_function(name, Linkage::Import, &sig)
            .map_err(|e| e.to_string())
    };

    let i64t = types::I64;
    let i32t = types::I32;

    Ok(HelperIds {
        add: decl(module, "sje_rt_add", &[ptr_ty, i64t, i64t], Some(i64t))?,
        sub: decl(module, "sje_rt_sub", &[ptr_ty, i64t, i64t], Some(i64t))?,
        mul: decl(module, "sje_rt_mul", &[ptr_ty, i64t, i64t], Some(i64t))?,
        div: decl(module, "sje_rt_div", &[ptr_ty, i64t, i64t], Some(i64t))?,
        rem: decl(module, "sje_rt_rem", &[ptr_ty, i64t, i64t], Some(i64t))?,
        pow: decl(module, "sje_rt_pow", &[ptr_ty, i64t, i64t], Some(i64t))?,
        neg: decl(module, "sje_rt_neg", &[ptr_ty, i64t], Some(i64t))?,
        bit_not: decl(module, "sje_rt_bit_not", &[ptr_ty, i64t], Some(i64t))?,
        bit_and: decl(module, "sje_rt_bit_and", &[ptr_ty, i64t, i64t], Some(i64t))?,
        bit_or: decl(module, "sje_rt_bit_or", &[ptr_ty, i64t, i64t], Some(i64t))?,
        bit_xor: decl(module, "sje_rt_bit_xor", &[ptr_ty, i64t, i64t], Some(i64t))?,
        shl: decl(module, "sje_rt_shl", &[ptr_ty, i64t, i64t], Some(i64t))?,
        shr: decl(module, "sje_rt_shr", &[ptr_ty, i64t, i64t], Some(i64t))?,
        ushr: decl(module, "sje_rt_ushr", &[ptr_ty, i64t, i64t], Some(i64t))?,
        inc: decl(module, "sje_rt_inc", &[ptr_ty, i64t], Some(i64t))?,
        dec: decl(module, "sje_rt_dec", &[ptr_ty, i64t], Some(i64t))?,
        to_number: decl(module, "sje_rt_to_number", &[ptr_ty, i64t], Some(i64t))?,
        to_string: decl(module, "sje_rt_to_string", &[ptr_ty, i64t], Some(i64t))?,
        to_boolean: decl(module, "sje_rt_to_boolean", &[ptr_ty, i64t], Some(i64t))?,
        r#typeof: decl(module, "sje_rt_typeof", &[ptr_ty, i64t], Some(i64t))?,
        strict_eq: decl(
            module,
            "sje_rt_strict_eq",
            &[ptr_ty, i64t, i64t],
            Some(i64t),
        )?,
        eq: decl(module, "sje_rt_eq", &[ptr_ty, i64t, i64t], Some(i64t))?,
        lt: decl(module, "sje_rt_lt", &[ptr_ty, i64t, i64t], Some(i64t))?,
        le: decl(module, "sje_rt_le", &[ptr_ty, i64t, i64t], Some(i64t))?,
        r#in: decl(module, "sje_rt_in", &[ptr_ty, i64t, i64t], Some(i64t))?,
        instanceof: decl(
            module,
            "sje_rt_instanceof",
            &[ptr_ty, i64t, i64t],
            Some(i64t),
        )?,
        get_global: decl(module, "sje_rt_get_global", &[ptr_ty, i32t], Some(i64t))?,
        set_global: decl(module, "sje_rt_set_global", &[ptr_ty, i32t, i64t], None)?,
        new_object: decl(module, "sje_rt_new_object", &[ptr_ty, i32t], Some(i64t))?,
        new_array: decl(
            module,
            "sje_rt_new_array",
            &[ptr_ty, ptr_ty, i32t],
            Some(i64t),
        )?,
        array_push: decl(module, "sje_rt_array_push", &[ptr_ty, i64t, i64t], None)?,
        array_spread: decl(
            module,
            "sje_rt_array_spread",
            &[ptr_ty, i64t, i64t],
            Some(i64t),
        )?,
        object_spread: decl(
            module,
            "sje_rt_object_spread",
            &[ptr_ty, i64t, i64t],
            Some(i64t),
        )?,
        get_prop: decl(
            module,
            "sje_rt_get_prop",
            &[ptr_ty, i64t, i32t, i32t, i32t],
            Some(i64t),
        )?,
        set_prop: decl(
            module,
            "sje_rt_set_prop",
            &[ptr_ty, i64t, i32t, i64t, i32t, i32t],
            Some(i64t),
        )?,
        get_elem: decl(module, "sje_rt_get_elem", &[ptr_ty, i64t, i64t], Some(i64t))?,
        set_elem: decl(
            module,
            "sje_rt_set_elem",
            &[ptr_ty, i64t, i64t, i64t],
            Some(i64t),
        )?,
        define_own_prop: decl(
            module,
            "sje_rt_define_own_prop",
            &[ptr_ty, i64t, i32t, i64t],
            Some(i64t),
        )?,
        define_data_prop: decl(
            module,
            "sje_rt_define_data_prop",
            &[ptr_ty, i64t, i64t, i64t],
            Some(i64t),
        )?,
        delete_elem: decl(
            module,
            "sje_rt_delete_elem",
            &[ptr_ty, i64t, i64t],
            Some(i64t),
        )?,
        object_keys: decl(module, "sje_rt_object_keys", &[ptr_ty, i64t], Some(i64t))?,
        set_proto: decl(module, "sje_rt_set_proto", &[ptr_ty, i64t, i64t], None)?,
        define_accessor: decl(
            module,
            "sje_rt_define_accessor",
            &[ptr_ty, i64t, i64t, i64t, i32t],
            None,
        )?,
        make_closure: decl(
            module,
            "sje_rt_make_closure",
            &[ptr_ty, i32t, i64t],
            Some(i64t),
        )?,
        call: decl(
            module,
            "sje_rt_call",
            &[ptr_ty, i64t, ptr_ty, i32t],
            Some(i64t),
        )?,
        call_method: decl(
            module,
            "sje_rt_call_method",
            &[ptr_ty, i64t, i32t, ptr_ty, i32t, i32t, i32t],
            Some(i64t),
        )?,
        call_known: decl(
            module,
            "sje_rt_call_known",
            &[ptr_ty, i32t, ptr_ty, i32t],
            Some(i64t),
        )?,
        call_spread: decl(
            module,
            "sje_rt_call_spread",
            &[ptr_ty, i64t, i64t, i64t],
            Some(i64t),
        )?,
        construct: decl(
            module,
            "sje_rt_construct",
            &[ptr_ty, i64t, ptr_ty, i32t],
            Some(i64t),
        )?,
        throw: decl(module, "sje_rt_throw", &[ptr_ty, i64t], Some(i64t))?,
    })
}

/// Compiles all eligible functions of `compiled` into the Cranelift `Module`
/// (either a `JITModule` or an `ObjectModule`). Returns `Vec<Option<ClFuncId>>`
/// indexed by `proto_id`.
pub fn compile_to_cranelift<M: Module>(
    compiled: &CompiledModule,
    cl_module: &mut M,
) -> Result<Vec<Option<ClFuncId>>, String> {
    let ptr_ty = cl_module.target_config().pointer_type();
    let helpers = declare_helpers(cl_module, ptr_ty)?;

    // Pass 1: Declare every eligible function AND its optional unboxed `i32` twin.
    let mut fn_ids: Vec<Option<ClFuncId>> = vec![None; compiled.functions.len()];
    let mut i32_fn_ids: Vec<Option<ClFuncId>> = vec![None; compiled.functions.len()];

    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        if !is_native_eligible(compiled, proto) {
            continue;
        }
        let mut sig = cl_module.make_signature();
        sig.params.push(AbiParam::new(ptr_ty)); // ctx
        sig.params.push(AbiParam::new(types::I64)); // this_val
        for _ in 0..proto.arity {
            sig.params.push(AbiParam::new(types::I64));
        }
        sig.returns.push(AbiParam::new(types::I64));

        let sym_name = format!("sje_fn_{proto_id}");
        let fid = cl_module
            .declare_function(&sym_name, Linkage::Export, &sig)
            .map_err(|e| e.to_string())?;
        fn_ids[proto_id] = Some(fid);

        if is_pure_int_eligible(compiled, proto_id as u32, proto) {
            let mut isig = cl_module.make_signature();
            for _ in 0..proto.arity {
                isig.params.push(AbiParam::new(types::I32));
            }
            isig.returns.push(AbiParam::new(types::I64));
            let isym = format!("sje_fn_i32_{proto_id}");
            let ifid = cl_module
                .declare_function(&isym, Linkage::Local, &isig)
                .map_err(|e| e.to_string())?;
            i32_fn_ids[proto_id] = Some(ifid);
        }
    }

    let mut ctx = cl_module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();

    // Pass 2a: Define unboxed `i32` twin functions.
    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        let Some(cl_ifid) = i32_fn_ids[proto_id] else {
            continue;
        };
        ctx.clear();
        ctx.func.signature = cl_module.make_signature();
        for _ in 0..proto.arity {
            ctx.func.signature.params.push(AbiParam::new(types::I32));
        }
        ctx.func.signature.returns.push(AbiParam::new(types::I64));

        lower_pure_i32_function(proto, cl_ifid, cl_module, &mut ctx, &mut fb_ctx);
        cl_module
            .define_function(cl_ifid, &mut ctx)
            .map_err(|e| format!("Cranelift i32 codegen failed for fn {proto_id}: {e:?}"))?;
    }

    // Pass 2b: Define standard NaN-boxed functions (with fast prologue to i32 twin if present).
    for (proto_id, proto) in compiled.functions.iter().enumerate() {
        let Some(cl_fid) = fn_ids[proto_id] else {
            continue;
        };
        ctx.clear();
        ctx.func.signature = cl_module.make_signature();
        ctx.func.signature.params.push(AbiParam::new(ptr_ty));
        ctx.func.signature.params.push(AbiParam::new(types::I64));
        for _ in 0..proto.arity {
            ctx.func.signature.params.push(AbiParam::new(types::I64));
        }
        ctx.func.signature.returns.push(AbiParam::new(types::I64));

        lower_function(
            compiled,
            proto_id as u32,
            proto,
            &fn_ids,
            i32_fn_ids[proto_id],
            &helpers,
            cl_module,
            &mut ctx,
            &mut fb_ctx,
            ptr_ty,
        );

        cl_module
            .define_function(cl_fid, &mut ctx)
            .map_err(|e| format!("Cranelift codegen failed for fn {proto_id}: {e:?}"))?;
    }

    Ok(fn_ids)
}

/// Lowers a pure numeric function into raw unboxed `i32` Cranelift SSA with
/// zero NaN-boxing overhead and exact hardware overflow deoptimization.
fn lower_pure_i32_function<M: Module>(
    proto: &FunctionProto,
    self_ifid: ClFuncId,
    cl_module: &mut M,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
) {
    let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);
    let self_ref = cl_module.declare_func_in_func(self_ifid, b.func);

    let mut pc_blocks: BTreeMap<usize, Block> = BTreeMap::new();
    let entry_block = b.create_block();
    pc_blocks.insert(0, entry_block);
    for &instr in &proto.code {
        if let Some(t) = instr_jump_target(instr) {
            pc_blocks
                .entry(t as usize)
                .or_insert_with(|| b.create_block());
        }
    }
    let deopt_block = b.create_block();
    b.set_cold_block(deopt_block);

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let entry_params = b.block_params(entry_block).to_vec();
    let zero_i32 = b.ins().iconst(types::I32, 0);
    let mut vars: Vec<Variable> = Vec::with_capacity(proto.num_regs as usize);
    for r in 0..proto.num_regs {
        let var = b.declare_var(types::I32);
        let init = if r < proto.arity {
            entry_params[r as usize]
        } else {
            zero_i32
        };
        b.def_var(var, init);
        vars.push(var);
    }

    let mut terminated = false;
    let mut pc = 0usize;
    while pc < proto.code.len() {
        let instr = proto.code[pc];
        if pc > 0
            && let Some(&blk) = pc_blocks.get(&pc)
        {
            if !terminated {
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            terminated = false;
        }
        if terminated {
            pc += 1;
            continue;
        }

        // Fuse `(a + b) | 0` and `(a - b) | 0` into a single wrapping `iadd`/`isub`
        // without overflow deopt (exact for all `i32` inputs because `a ± b` is exact
        // in IEEE-754 `f64` and `ToInt32` truncates modulo 2^32).
        if pc + 2 < proto.code.len()
            && !pc_blocks.contains_key(&(pc + 1))
            && !pc_blocks.contains_key(&(pc + 2))
            && let Instr::LoadInt {
                dst: zero_reg,
                imm: 0,
            } = proto.code[pc + 1]
            && let Instr::BitOr {
                dst: out_dst,
                lhs: or_lhs,
                rhs: or_rhs,
            } = proto.code[pc + 2]
            && or_rhs == zero_reg
        {
            match instr {
                Instr::Add { dst: tmp, lhs, rhs } if tmp == or_lhs => {
                    let a = b.use_var(vars[lhs as usize]);
                    let c = b.use_var(vars[rhs as usize]);
                    let sum = b.ins().iadd(a, c);
                    b.def_var(vars[tmp as usize], sum);
                    b.def_var(vars[zero_reg as usize], zero_i32);
                    b.def_var(vars[out_dst as usize], sum);
                    pc += 3;
                    continue;
                }
                Instr::Sub { dst: tmp, lhs, rhs } if tmp == or_lhs => {
                    let a = b.use_var(vars[lhs as usize]);
                    let c = b.use_var(vars[rhs as usize]);
                    let diff = b.ins().isub(a, c);
                    b.def_var(vars[tmp as usize], diff);
                    b.def_var(vars[zero_reg as usize], zero_i32);
                    b.def_var(vars[out_dst as usize], diff);
                    pc += 3;
                    continue;
                }
                _ => {}
            }
        }

        match instr {
            Instr::LoadInt { dst, imm } => {
                let v = b.ins().iconst(types::I32, imm as i64);
                b.def_var(vars[dst as usize], v);
            }
            Instr::Move { dst, src } => {
                let v = b.use_var(vars[src as usize]);
                b.def_var(vars[dst as usize], v);
            }
            Instr::Add { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let (sum, ovf) = b.ins().sadd_overflow(a, c);
                let ok = b.create_block();
                b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(vars[dst as usize], sum);
            }
            Instr::AddIntImm { dst, lhs, imm } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.ins().iconst(types::I32, imm as i64);
                let (sum, ovf) = b.ins().sadd_overflow(a, c);
                let ok = b.create_block();
                b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(vars[dst as usize], sum);
            }
            Instr::Sub { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let (diff, ovf) = b.ins().ssub_overflow(a, c);
                let ok = b.create_block();
                b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(vars[dst as usize], diff);
            }
            Instr::SubIntImm { dst, lhs, imm } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.ins().iconst(types::I32, imm as i64);
                let (diff, ovf) = b.ins().ssub_overflow(a, c);
                let ok = b.create_block();
                b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(vars[dst as usize], diff);
            }
            Instr::Mul { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let (prod, mut ovf) = b.ins().smul_overflow(a, c);
                let is_zero = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                let neg_bits = b.ins().bor(a, c);
                let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, neg_bits, 0);
                let neg_zero = b.ins().band(is_zero, any_neg);
                ovf = b.ins().bor(ovf, neg_zero);
                let ok = b.create_block();
                b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(vars[dst as usize], prod);
            }
            Instr::BitAnd { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let r = b.ins().band(a, c);
                b.def_var(vars[dst as usize], r);
            }
            Instr::BitOr { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let r = b.ins().bor(a, c);
                b.def_var(vars[dst as usize], r);
            }
            Instr::BitXor { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let r = b.ins().bxor(a, c);
                b.def_var(vars[dst as usize], r);
            }
            Instr::Shl { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let amt = b.ins().band_imm_s(c, 0x1f);
                let r = b.ins().ishl(a, amt);
                b.def_var(vars[dst as usize], r);
            }
            Instr::Shr { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let amt = b.ins().band_imm_s(c, 0x1f);
                let r = b.ins().sshr(a, amt);
                b.def_var(vars[dst as usize], r);
            }
            Instr::BitNot { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let r = b.ins().bnot(a);
                b.def_var(vars[dst as usize], r);
            }
            Instr::Inc { reg } => {
                let a = b.use_var(vars[reg as usize]);
                let one = b.ins().iconst(types::I32, 1);
                let (sum, ovf) = b.ins().sadd_overflow(a, one);
                let ok = b.create_block();
                b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(vars[reg as usize], sum);
            }
            Instr::Dec { reg } => {
                let a = b.use_var(vars[reg as usize]);
                let one = b.ins().iconst(types::I32, 1);
                let (diff, ovf) = b.ins().ssub_overflow(a, one);
                let ok = b.create_block();
                b.ins().brif(ovf, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(vars[reg as usize], diff);
            }
            Instr::Neg { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let is_zero = b.ins().icmp_imm_s(IntCC::Equal, a, 0);
                let is_min = b.ins().icmp_imm_s(IntCC::Equal, a, i32::MIN as i64);
                let bad = b.ins().bor(is_zero, is_min);
                let ok = b.create_block();
                b.ins().brif(bad, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                let r = b.ins().ineg(a);
                b.def_var(vars[dst as usize], r);
            }
            Instr::Jump { target } => {
                b.ins().jump(pc_blocks[&(target as usize)], &[]);
                terminated = true;
            }
            Instr::LtJumpFalse { lhs, rhs, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = b.ins().icmp(IntCC::SignedLessThan, a, c);
                let fall = b.create_block();
                b.ins()
                    .brif(cond, fall, &[], pc_blocks[&(target as usize)], &[]);
                b.switch_to_block(fall);
            }
            Instr::LeJumpFalse { lhs, rhs, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = b.ins().icmp(IntCC::SignedLessThanOrEqual, a, c);
                let fall = b.create_block();
                b.ins()
                    .brif(cond, fall, &[], pc_blocks[&(target as usize)], &[]);
                b.switch_to_block(fall);
            }
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let cond = b.ins().icmp_imm_s(IntCC::SignedLessThan, a, imm as i64);
                let fall = b.create_block();
                b.ins()
                    .brif(cond, fall, &[], pc_blocks[&(target as usize)], &[]);
                b.switch_to_block(fall);
            }
            Instr::CallKnown {
                dst,
                args_start,
                argc,
                ..
            } => {
                let mut call_args = Vec::with_capacity(argc as usize);
                for i in 0..argc {
                    call_args.push(b.use_var(vars[(args_start + i) as usize]));
                }
                let call = b.ins().call(self_ref, &call_args);
                let raw = b.inst_results(call)[0];
                let is_deopt = b.ins().icmp_imm_s(IntCC::Equal, raw, I32_DEOPT_SENTINEL);
                let ok = b.create_block();
                b.ins().brif(is_deopt, deopt_block, &[], ok, &[]);
                b.switch_to_block(ok);
                let res_i32 = b.ins().ireduce(types::I32, raw);
                b.def_var(vars[dst as usize], res_i32);
            }
            Instr::Return { val } => {
                let v = b.use_var(vars[val as usize]);
                let ext = b.ins().sextend(types::I64, v);
                b.ins().return_(&[ext]);
                terminated = true;
            }
            Instr::Nop => {}
            _ => unreachable!("excluded by is_pure_int_eligible"),
        }
        pc += 1;
    }

    if !terminated {
        let z = b.ins().iconst(types::I64, 0);
        b.ins().return_(&[z]);
    }

    b.switch_to_block(deopt_block);
    let sentinel = b.ins().iconst(types::I64, I32_DEOPT_SENTINEL);
    b.ins().return_(&[sentinel]);

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
}

#[allow(clippy::too_many_arguments)]
fn lower_function<M: Module>(
    compiled: &CompiledModule,
    proto_id: u32,
    proto: &FunctionProto,
    fn_ids: &[Option<ClFuncId>],
    i32_twin: Option<ClFuncId>,
    helpers: &HelperIds,
    cl_module: &mut M,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: types::Type,
) {
    let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);

    let h_add = cl_module.declare_func_in_func(helpers.add, b.func);
    let h_sub = cl_module.declare_func_in_func(helpers.sub, b.func);
    let h_mul = cl_module.declare_func_in_func(helpers.mul, b.func);
    let h_div = cl_module.declare_func_in_func(helpers.div, b.func);
    let h_rem = cl_module.declare_func_in_func(helpers.rem, b.func);
    let h_pow = cl_module.declare_func_in_func(helpers.pow, b.func);
    let h_neg = cl_module.declare_func_in_func(helpers.neg, b.func);
    let h_bit_not = cl_module.declare_func_in_func(helpers.bit_not, b.func);
    let h_bit_and = cl_module.declare_func_in_func(helpers.bit_and, b.func);
    let h_bit_or = cl_module.declare_func_in_func(helpers.bit_or, b.func);
    let h_bit_xor = cl_module.declare_func_in_func(helpers.bit_xor, b.func);
    let h_shl = cl_module.declare_func_in_func(helpers.shl, b.func);
    let h_shr = cl_module.declare_func_in_func(helpers.shr, b.func);
    let h_ushr = cl_module.declare_func_in_func(helpers.ushr, b.func);
    let h_inc = cl_module.declare_func_in_func(helpers.inc, b.func);
    let h_dec = cl_module.declare_func_in_func(helpers.dec, b.func);
    let h_to_number = cl_module.declare_func_in_func(helpers.to_number, b.func);
    let h_to_string = cl_module.declare_func_in_func(helpers.to_string, b.func);
    let h_to_boolean = cl_module.declare_func_in_func(helpers.to_boolean, b.func);
    let h_typeof = cl_module.declare_func_in_func(helpers.r#typeof, b.func);
    let h_strict_eq = cl_module.declare_func_in_func(helpers.strict_eq, b.func);
    let h_eq = cl_module.declare_func_in_func(helpers.eq, b.func);
    let h_lt = cl_module.declare_func_in_func(helpers.lt, b.func);
    let h_le = cl_module.declare_func_in_func(helpers.le, b.func);
    let h_in = cl_module.declare_func_in_func(helpers.r#in, b.func);
    let h_instanceof = cl_module.declare_func_in_func(helpers.instanceof, b.func);
    let h_get_global = cl_module.declare_func_in_func(helpers.get_global, b.func);
    let h_set_global = cl_module.declare_func_in_func(helpers.set_global, b.func);
    let h_new_object = cl_module.declare_func_in_func(helpers.new_object, b.func);
    let h_new_array = cl_module.declare_func_in_func(helpers.new_array, b.func);
    let h_array_push = cl_module.declare_func_in_func(helpers.array_push, b.func);
    let h_array_spread = cl_module.declare_func_in_func(helpers.array_spread, b.func);
    let h_object_spread = cl_module.declare_func_in_func(helpers.object_spread, b.func);
    let h_get_prop = cl_module.declare_func_in_func(helpers.get_prop, b.func);
    let h_set_prop = cl_module.declare_func_in_func(helpers.set_prop, b.func);
    let h_get_elem = cl_module.declare_func_in_func(helpers.get_elem, b.func);
    let h_set_elem = cl_module.declare_func_in_func(helpers.set_elem, b.func);
    let h_define_own_prop = cl_module.declare_func_in_func(helpers.define_own_prop, b.func);
    let h_define_data_prop = cl_module.declare_func_in_func(helpers.define_data_prop, b.func);
    let h_delete_elem = cl_module.declare_func_in_func(helpers.delete_elem, b.func);
    let h_object_keys = cl_module.declare_func_in_func(helpers.object_keys, b.func);
    let h_set_proto = cl_module.declare_func_in_func(helpers.set_proto, b.func);
    let h_define_accessor = cl_module.declare_func_in_func(helpers.define_accessor, b.func);
    let h_make_closure = cl_module.declare_func_in_func(helpers.make_closure, b.func);
    let h_call = cl_module.declare_func_in_func(helpers.call, b.func);
    let h_call_method = cl_module.declare_func_in_func(helpers.call_method, b.func);
    let h_call_known = cl_module.declare_func_in_func(helpers.call_known, b.func);
    let h_call_spread = cl_module.declare_func_in_func(helpers.call_spread, b.func);
    let h_construct = cl_module.declare_func_in_func(helpers.construct, b.func);
    let h_throw = cl_module.declare_func_in_func(helpers.throw, b.func);

    let i32_twin_ref = i32_twin.map(|id| cl_module.declare_func_in_func(id, b.func));

    let mut direct_refs: Vec<Option<FuncRef>> = vec![None; fn_ids.len()];
    for (idx, &opt_fid) in fn_ids.iter().enumerate() {
        if let Some(fid) = opt_fid {
            direct_refs[idx] = Some(cl_module.declare_func_in_func(fid, b.func));
        }
    }

    let mut max_args: u32 = 0;
    for &instr in &proto.code {
        match instr {
            Instr::Call { argc, .. }
            | Instr::CallMethod { argc, .. }
            | Instr::CallKnown { argc, .. }
            | Instr::Construct { argc, .. } => max_args = max_args.max(argc as u32),
            Instr::NewArray { count, .. } => max_args = max_args.max(count as u32),
            _ => {}
        }
    }
    let args_slot: Option<StackSlot> = if max_args > 0 {
        Some(b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            max_args * 8,
            3,
        )))
    } else {
        None
    };

    let mut pc_blocks: BTreeMap<usize, Block> = BTreeMap::new();
    let entry_block = b.create_block();
    // `init_block` defines the registers and links the root frame once per call.
    // `body_block` holds the first instruction, which a loop can jump back to.
    let init_block = b.create_block();
    let body_block = b.create_block();
    pc_blocks.insert(0, body_block);
    for &instr in &proto.code {
        if let Some(t) = instr_jump_target(instr) {
            pc_blocks
                .entry(t as usize)
                .or_insert_with(|| b.create_block());
        }
    }
    let exc_block = b.create_block();
    b.set_cold_block(exc_block);
    let uses_floats = proto_uses_floats(compiled, proto);

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let entry_params = b.block_params(entry_block).to_vec();
    let ctx_val = entry_params[0];
    let this_val = entry_params[1];

    // Fast prologue: if this function has an unboxed `i32` twin and all arguments
    // are `i32`, execute the unboxed native twin immediately!
    if let Some(twin_ref) = i32_twin_ref {
        let mut all_int = emit_is_i32(&mut b, entry_params[2]);
        for i in 1..proto.arity as usize {
            let ok = emit_is_i32(&mut b, entry_params[2 + i]);
            all_int = b.ins().band(all_int, ok);
        }
        let fast_call_blk = b.create_block();
        b.ins().brif(all_int, fast_call_blk, &[], init_block, &[]);

        b.switch_to_block(fast_call_blk);
        let mut i32_args = Vec::with_capacity(proto.arity as usize);
        for i in 0..proto.arity as usize {
            i32_args.push(b.ins().ireduce(types::I32, entry_params[2 + i]));
        }
        let call = b.ins().call(twin_ref, &i32_args);
        let raw = b.inst_results(call)[0];
        let is_deopt = b.ins().icmp_imm_s(IntCC::Equal, raw, I32_DEOPT_SENTINEL);
        let ret_fast_blk = b.create_block();
        b.ins().brif(is_deopt, init_block, &[], ret_fast_blk, &[]);

        b.switch_to_block(ret_fast_blk);
        let res_i32 = b.ins().ireduce(types::I32, raw);
        let boxed = emit_box_i32(&mut b, res_i32);
        b.ins().return_(&[boxed]);
    } else {
        b.ins().jump(init_block, &[]);
    }

    b.switch_to_block(init_block);

    let undef_val = b
        .ins()
        .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64);
    let mut vars: Vec<Variable> = Vec::with_capacity(proto.num_regs as usize);
    for r in 0..proto.num_regs {
        let var = b.declare_var(types::I64);
        let init = if r < proto.arity {
            entry_params[2 + r as usize]
        } else {
            undef_val
        };
        b.def_var(var, init);
        vars.push(var);
    }

    let roots = RootFrame::new(&mut b, proto, &vars, ptr_ty);
    roots.link(&mut b, ctx_val, this_val);

    let ptr_bytes = ptr_ty.bytes() as i32;
    let consts_ptr_offset = 2 * ptr_bytes;
    let fast_arrays_offset = 4 * ptr_bytes;
    let fast_objects_offset = 5 * ptr_bytes;
    let ics_ptrs_offset = 6 * ptr_bytes;

    // Cache this function's IC table pointer once at function entry (IC slice never moves!).
    let fn_ics_ptr = if proto.ic_count > 0 {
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

    b.ins().jump(body_block, &[]);
    b.switch_to_block(body_block);

    let mut terminated = false;

    for (pc, &instr) in proto.code.iter().enumerate() {
        if pc > 0
            && let Some(&blk) = pc_blocks.get(&pc)
        {
            if !terminated {
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            terminated = false;
        }
        if terminated {
            continue;
        }
        roots.begin(&mut b, pc, instr);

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
                let name_v = b.ins().iconst(types::I32, name as i64);
                let call = b.ins().call(h_get_global, &[ctx_val, name_v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetGlobal { name, src } => {
                let name_v = b.ins().iconst(types::I32, name as i64);
                let val = b.use_var(vars[src as usize]);
                b.ins().call(h_set_global, &[ctx_val, name_v, val]);
            }
            Instr::Add { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if uses_floats {
                    emit_float_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        FloatArithOp::Add,
                        h_add,
                        exc_block,
                    )
                } else {
                    emit_int_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        IntArithOp::Add,
                        h_add,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::AddIntImm { dst, lhs, imm } => {
                let a = b.use_var(vars[lhs as usize]);
                let res = if uses_floats {
                    emit_float_arith_imm(
                        &mut b, &roots, ctx_val, a, imm as i32, true, h_add, exc_block,
                    )
                } else {
                    emit_int_arith_imm(
                        &mut b, &roots, ctx_val, a, imm as i32, true, h_add, exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Sub { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if uses_floats {
                    emit_float_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        FloatArithOp::Sub,
                        h_sub,
                        exc_block,
                    )
                } else {
                    emit_int_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        IntArithOp::Sub,
                        h_sub,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::SubIntImm { dst, lhs, imm } => {
                let a = b.use_var(vars[lhs as usize]);
                let res = if uses_floats {
                    emit_float_arith_imm(
                        &mut b, &roots, ctx_val, a, imm as i32, false, h_sub, exc_block,
                    )
                } else {
                    emit_int_arith_imm(
                        &mut b, &roots, ctx_val, a, imm as i32, false, h_sub, exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Mul { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = if uses_floats {
                    emit_float_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        FloatArithOp::Mul,
                        h_mul,
                        exc_block,
                    )
                } else {
                    emit_int_arith_binop(
                        &mut b,
                        &roots,
                        ctx_val,
                        a,
                        c,
                        IntArithOp::Mul,
                        h_mul,
                        exc_block,
                    )
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::Div { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_float_arith_binop(
                    &mut b,
                    &roots,
                    ctx_val,
                    a,
                    c,
                    FloatArithOp::Div,
                    h_div,
                    exc_block,
                );
                b.def_var(vars[dst as usize], res);
            }
            Instr::Rem { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_int_rem(&mut b, &roots, ctx_val, a, c, h_rem, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Pow { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill_if_object(&mut b, &[a, c]);
                let call = b.ins().call(h_pow, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Neg { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let res = if uses_floats {
                    emit_float_neg(&mut b, &roots, ctx_val, a, h_neg, exc_block)
                } else {
                    roots.spill_if_object(&mut b, &[a]);
                    let call = b.ins().call(h_neg, &[ctx_val, a]);
                    let r = b.inst_results(call)[0];
                    emit_exc_check(&mut b, r, exc_block);
                    r
                };
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitNot { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let res = emit_bitnot_fast(&mut b, &roots, ctx_val, a, h_bit_not, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitAnd { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_bit_binop(
                    &mut b,
                    &roots,
                    ctx_val,
                    a,
                    c,
                    BitOp::And,
                    h_bit_and,
                    exc_block,
                );
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitOr { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_bit_binop(
                    &mut b,
                    &roots,
                    ctx_val,
                    a,
                    c,
                    BitOp::Or,
                    h_bit_or,
                    exc_block,
                );
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitXor { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_bit_binop(
                    &mut b,
                    &roots,
                    ctx_val,
                    a,
                    c,
                    BitOp::Xor,
                    h_bit_xor,
                    exc_block,
                );
                b.def_var(vars[dst as usize], res);
            }
            Instr::Shl { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res =
                    emit_bit_binop(&mut b, &roots, ctx_val, a, c, BitOp::Shl, h_shl, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Shr { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res =
                    emit_bit_binop(&mut b, &roots, ctx_val, a, c, BitOp::Shr, h_shr, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ushr { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill_if_object(&mut b, &[a, c]);
                let call = b.ins().call(h_ushr, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Inc { reg } => {
                let a = b.use_var(vars[reg as usize]);
                let res = emit_int_inc_dec(&mut b, &roots, ctx_val, a, true, h_inc, exc_block);
                b.def_var(vars[reg as usize], res);
            }
            Instr::Dec { reg } => {
                let a = b.use_var(vars[reg as usize]);
                let res = emit_int_inc_dec(&mut b, &roots, ctx_val, a, false, h_dec, exc_block);
                b.def_var(vars[reg as usize], res);
            }
            Instr::ToNumber { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                roots.spill_if_object(&mut b, &[a]);
                let call = b.ins().call(h_to_number, &[ctx_val, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::ToString { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                roots.spill_if_object(&mut b, &[a]);
                let call = b.ins().call(h_to_string, &[ctx_val, a]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Not { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let truthy = emit_to_bool(&mut b, ctx_val, a, h_to_boolean);
                let t_val = b.ins().iconst(types::I64, JsValue::TRUE.raw_bits() as i64);
                let f_val = b.ins().iconst(types::I64, JsValue::FALSE.raw_bits() as i64);
                let res = b.ins().select(truthy, f_val, t_val);
                b.def_var(vars[dst as usize], res);
            }
            Instr::TypeOf { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let call = b.ins().call(h_typeof, &[ctx_val, a]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::StrictEq { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = emit_strict_eq(&mut b, ctx_val, a, c, h_strict_eq);
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::StrictNe { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = emit_strict_eq(&mut b, ctx_val, a, c, h_strict_eq);
                let t_val = b.ins().iconst(types::I64, JsValue::TRUE.raw_bits() as i64);
                let f_val = b.ins().iconst(types::I64, JsValue::FALSE.raw_bits() as i64);
                let res = b.ins().select(cond, f_val, t_val);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Eq { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let call = b.ins().call(h_eq, &[ctx_val, a, c]);
                let rv = b.inst_results(call)[0];
                let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
                let res = bool_to_jsval(&mut b, nz);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ne { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let call = b.ins().call(h_eq, &[ctx_val, a, c]);
                let rv = b.inst_results(call)[0];
                let eqz = b.ins().icmp_imm_s(IntCC::Equal, rv, 0);
                let res = bool_to_jsval(&mut b, eqz);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Lt { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if uses_floats {
                    emit_float_cmp(&mut b, ctx_val, a, c, FloatCC::LessThan, h_lt)
                } else {
                    emit_int_cmp(&mut b, ctx_val, a, c, IntCC::SignedLessThan, h_lt)
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Le { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if uses_floats {
                    emit_float_cmp(&mut b, ctx_val, a, c, FloatCC::LessThanOrEqual, h_le)
                } else {
                    emit_int_cmp(&mut b, ctx_val, a, c, IntCC::SignedLessThanOrEqual, h_le)
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Gt { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if uses_floats {
                    emit_float_cmp(&mut b, ctx_val, c, a, FloatCC::LessThan, h_lt)
                } else {
                    emit_int_cmp(&mut b, ctx_val, c, a, IntCC::SignedLessThan, h_lt)
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ge { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if uses_floats {
                    emit_float_cmp(&mut b, ctx_val, c, a, FloatCC::LessThanOrEqual, h_le)
                } else {
                    emit_int_cmp(&mut b, ctx_val, c, a, IntCC::SignedLessThanOrEqual, h_le)
                };
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::In { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h_in, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h_instanceof, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Jump { target } => {
                let tgt = pc_blocks[&(target as usize)];
                b.ins().jump(tgt, &[]);
                terminated = true;
            }
            Instr::JumpIfFalse { cond, target } => {
                let v = b.use_var(vars[cond as usize]);
                let truthy = emit_to_bool(&mut b, ctx_val, v, h_to_boolean);
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(truthy, fall, &[], tgt, &[]);
                b.switch_to_block(fall);
            }
            Instr::JumpIfTrue { cond, target } => {
                let v = b.use_var(vars[cond as usize]);
                let truthy = emit_to_bool(&mut b, ctx_val, v, h_to_boolean);
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(truthy, tgt, &[], fall, &[]);
                b.switch_to_block(fall);
            }
            Instr::JumpIfNullish { val, target } => {
                let v = b.use_var(vars[val as usize]);
                let masked = b.ins().band_imm_s(v, !1i64);
                let is_nullish =
                    b.ins()
                        .icmp_imm_s(IntCC::Equal, masked, JsValue::UNDEFINED.raw_bits() as i64);
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(is_nullish, tgt, &[], fall, &[]);
                b.switch_to_block(fall);
            }
            Instr::JumpIfNotNullish { val, target } => {
                let v = b.use_var(vars[val as usize]);
                let masked = b.ins().band_imm_s(v, !1i64);
                let is_nullish =
                    b.ins()
                        .icmp_imm_s(IntCC::Equal, masked, JsValue::UNDEFINED.raw_bits() as i64);
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(is_nullish, fall, &[], tgt, &[]);
                b.switch_to_block(fall);
            }
            Instr::LtJumpFalse { lhs, rhs, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if uses_floats {
                    emit_float_cmp(&mut b, ctx_val, a, c, FloatCC::LessThan, h_lt)
                } else {
                    emit_int_cmp(&mut b, ctx_val, a, c, IntCC::SignedLessThan, h_lt)
                };
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(cond, fall, &[], tgt, &[]);
                b.switch_to_block(fall);
            }
            Instr::LeJumpFalse { lhs, rhs, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = if uses_floats {
                    emit_float_cmp(&mut b, ctx_val, a, c, FloatCC::LessThanOrEqual, h_le)
                } else {
                    emit_int_cmp(&mut b, ctx_val, a, c, IntCC::SignedLessThanOrEqual, h_le)
                };
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(cond, fall, &[], tgt, &[]);
                b.switch_to_block(fall);
            }
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let cond = if uses_floats {
                    emit_float_lt_imm(&mut b, ctx_val, a, imm as i32, h_lt)
                } else {
                    emit_int_lt_imm(&mut b, ctx_val, a, imm as i32, h_lt)
                };
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(cond, fall, &[], tgt, &[]);
                b.switch_to_block(fall);
            }
            Instr::NewObject { dst, cap } => {
                let cap_v = b.ins().iconst(types::I32, cap as i64);
                let call = b.ins().call(h_new_object, &[ctx_val, cap_v]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::NewArray { dst, start, count } => {
                let ptr = store_args_to_slot(&mut b, args_slot, &vars, start, count, ptr_ty);
                let cnt = b.ins().iconst(types::I32, count as i64);
                let call = b.ins().call(h_new_array, &[ctx_val, ptr, cnt]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::ArrayPush { arr, val } => {
                let a = b.use_var(vars[arr as usize]);
                let v = b.use_var(vars[val as usize]);
                b.ins().call(h_array_push, &[ctx_val, a, v]);
            }
            Instr::ArraySpread { arr, src } => {
                let a = b.use_var(vars[arr as usize]);
                let s = b.use_var(vars[src as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h_array_spread, &[ctx_val, a, s]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::ObjectSpread { obj, src } => {
                let o = b.use_var(vars[obj as usize]);
                let s = b.use_var(vars[src as usize]);
                let call = b.ins().call(h_object_spread, &[ctx_val, o, s]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::GetProp { dst, obj, key, ic } => {
                let o = b.use_var(vars[obj as usize]);
                let res = emit_get_prop_ic_inline(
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
                    h_get_prop,
                    exc_block,
                );
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetProp { obj, key, val, ic } => {
                let o = b.use_var(vars[obj as usize]);
                let v = b.use_var(vars[val as usize]);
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
                    h_set_prop,
                    exc_block,
                );
            }
            Instr::GetElem { dst, obj, key } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let res = emit_get_elem_inline(
                    &mut b,
                    &roots,
                    ctx_val,
                    o,
                    k,
                    fast_arrays_offset,
                    ptr_ty,
                    h_get_elem,
                    exc_block,
                );
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetElem { obj, key, val } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let v = b.use_var(vars[val as usize]);
                emit_set_elem_inline(
                    &mut b,
                    &roots,
                    ctx_val,
                    o,
                    k,
                    v,
                    fast_arrays_offset,
                    ptr_ty,
                    h_set_elem,
                    exc_block,
                );
            }
            Instr::DefineOwnProp { obj, key, val } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.ins().iconst(types::I32, i64::from(key));
                let v = b.use_var(vars[val as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h_define_own_prop, &[ctx_val, o, k, v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::DefineDataProp { obj, key, val } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let v = b.use_var(vars[val as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h_define_data_prop, &[ctx_val, o, k, v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::DeleteElem { dst, obj, key } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h_delete_elem, &[ctx_val, o, k]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::ObjectKeys { dst, obj } => {
                let o = b.use_var(vars[obj as usize]);
                let call = b.ins().call(h_object_keys, &[ctx_val, o]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::SetProto { obj, proto: p_reg } => {
                let o = b.use_var(vars[obj as usize]);
                let p = b.use_var(vars[p_reg as usize]);
                b.ins().call(h_set_proto, &[ctx_val, o, p]);
            }
            Instr::DefineAccessor {
                obj,
                key,
                func,
                is_setter,
            } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let f = b.use_var(vars[func as usize]);
                let s = b.ins().iconst(types::I32, i64::from(is_setter));
                b.ins().call(h_define_accessor, &[ctx_val, o, k, f, s]);
            }
            Instr::MakeClosure {
                dst,
                proto_id: child_id,
            } => {
                let cid = b.ins().iconst(types::I32, child_id as i64);
                let call = b.ins().call(h_make_closure, &[ctx_val, cid, this_val]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::CallKnown {
                dst,
                proto_id: target_proto,
                args_start,
                argc,
            } => {
                let target_arity = compiled.functions[target_proto as usize].arity;
                if let Some(callee_ref) = direct_refs[target_proto as usize]
                    && argc <= target_arity
                {
                    let mut call_args = Vec::with_capacity(2 + target_arity as usize);
                    call_args.push(ctx_val);
                    call_args.push(
                        b.ins()
                            .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64),
                    );
                    for i in 0..target_arity {
                        if i < argc {
                            call_args.push(b.use_var(vars[(args_start + i) as usize]));
                        } else {
                            call_args.push(
                                b.ins()
                                    .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64),
                            );
                        }
                    }
                    roots.spill(&mut b);
                    let call = b.ins().call(callee_ref, &call_args);
                    let res = b.inst_results(call)[0];
                    emit_exc_check(&mut b, res, exc_block);
                    b.def_var(vars[dst as usize], res);
                } else {
                    let ptr =
                        store_args_to_slot(&mut b, args_slot, &vars, args_start, argc, ptr_ty);
                    let pid = b.ins().iconst(types::I32, target_proto as i64);
                    let cnt = b.ins().iconst(types::I32, argc as i64);
                    roots.spill(&mut b);
                    let call = b.ins().call(h_call_known, &[ctx_val, pid, ptr, cnt]);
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
                let c = b.use_var(vars[callee as usize]);
                let ptr = store_args_to_slot(&mut b, args_slot, &vars, args_start, argc, ptr_ty);
                let cnt = b.ins().iconst(types::I32, argc as i64);
                roots.spill(&mut b);
                let call = b.ins().call(h_call, &[ctx_val, c, ptr, cnt]);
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
                let o = b.use_var(vars[obj as usize]);
                let k = b.ins().iconst(types::I32, key as i64);
                let ptr = store_args_to_slot(&mut b, args_slot, &vars, args_start, argc, ptr_ty);
                let cnt = b.ins().iconst(types::I32, argc as i64);
                let p = b.ins().iconst(types::I32, proto_id as i64);
                let ic_v = b.ins().iconst(types::I32, ic as i64);
                roots.spill(&mut b);
                let call = b
                    .ins()
                    .call(h_call_method, &[ctx_val, o, k, ptr, cnt, p, ic_v]);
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
                let c = b.use_var(vars[callee as usize]);
                let t = b.use_var(vars[this_reg as usize]);
                let a = b.use_var(vars[args_arr as usize]);
                roots.spill(&mut b);
                let call = b.ins().call(h_call_spread, &[ctx_val, c, t, a]);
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
                let c = b.use_var(vars[callee as usize]);
                let ptr = store_args_to_slot(&mut b, args_slot, &vars, args_start, argc, ptr_ty);
                let cnt = b.ins().iconst(types::I32, argc as i64);
                roots.spill(&mut b);
                let call = b.ins().call(h_construct, &[ctx_val, c, ptr, cnt]);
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
                let v = b.use_var(vars[val as usize]);
                let call = b.ins().call(h_throw, &[ctx_val, v]);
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
}

/// Inline shape-guarded object property read (`GetProp`) directly in machine code.
#[allow(clippy::too_many_arguments)]
fn emit_get_prop_ic_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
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
    emit_exc_check(b, res, exc_block);
    b.ins().jump(merge_blk, &[res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

/// Inline shape-guarded object property write (`SetProp`) directly in machine code.
#[allow(clippy::too_many_arguments)]
fn emit_set_prop_ic_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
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
    emit_exc_check(b, res, exc_block);
    b.ins().jump(merge_blk, &[]);

    b.switch_to_block(merge_blk);
}

/// Inline dense array indexed load (`arr[i]`) directly in machine code.
#[allow(clippy::too_many_arguments)]
fn emit_get_elem_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
    ctx: Value,
    obj: Value,
    key: Value,
    fast_arrays_offset: i32,
    ptr_ty: types::Type,
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    let check_bounds_blk = b.create_block();
    let hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let obj_tag = b.ins().band_imm_s(obj, TAG_MASK as i64);
    let key_tag = b.ins().band_imm_s(key, TAG_MASK as i64);
    let is_arr = b.ins().icmp_imm_s(IntCC::Equal, obj_tag, ARRAY_TAG as i64);
    let is_int = b.ins().icmp_imm_s(IntCC::Equal, key_tag, INT_TAG as i64);
    let fast_ok = b.ins().band(is_arr, is_int);
    b.ins().brif(fast_ok, check_bounds_blk, &[], slow_blk, &[]);

    b.switch_to_block(check_bounds_blk);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_size = core::mem::size_of::<FastArrayView>() as i64;
    let arr_idx32 = b.ins().ireduce(types::I32, obj);
    let arr_idx = b.ins().uextend(ptr_ty, arr_idx32);
    let arr_off = b.ins().imul_imm_s(arr_idx, view_size);
    let arrs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_arrays_offset);
    let view_ptr = b.ins().iadd(arrs_base, arr_off);
    let len = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), view_ptr, ptr_bytes);

    // Sign-extend `i32` index to pointer width: negative indices become huge
    // unsigned values, so one unsigned compare catches both `< 0` and `>= len`.
    let idx32 = b.ins().ireduce(types::I32, key);
    let idx = b.ins().sextend(ptr_ty, idx32);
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
    emit_exc_check(b, res, exc_block);
    b.ins().jump(merge_blk, &[res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

/// Inline dense array indexed store (`arr[i] = val`) directly in machine code.
#[allow(clippy::too_many_arguments)]
fn emit_set_elem_inline(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
    ctx: Value,
    obj: Value,
    key: Value,
    val: Value,
    fast_arrays_offset: i32,
    ptr_ty: types::Type,
    slow_fn: FuncRef,
    exc_block: Block,
) {
    let check_bounds_blk = b.create_block();
    let hit_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();

    let obj_tag = b.ins().band_imm_s(obj, TAG_MASK as i64);
    let key_tag = b.ins().band_imm_s(key, TAG_MASK as i64);
    let is_arr = b.ins().icmp_imm_s(IntCC::Equal, obj_tag, ARRAY_TAG as i64);
    let is_int = b.ins().icmp_imm_s(IntCC::Equal, key_tag, INT_TAG as i64);
    let fast_ok = b.ins().band(is_arr, is_int);
    b.ins().brif(fast_ok, check_bounds_blk, &[], slow_blk, &[]);

    b.switch_to_block(check_bounds_blk);
    let ptr_bytes = ptr_ty.bytes() as i32;
    let view_size = core::mem::size_of::<FastArrayView>() as i64;
    let arr_idx32 = b.ins().ireduce(types::I32, obj);
    let arr_idx = b.ins().uextend(ptr_ty, arr_idx32);
    let arr_off = b.ins().imul_imm_s(arr_idx, view_size);
    let arrs_base = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), ctx, fast_arrays_offset);
    let view_ptr = b.ins().iadd(arrs_base, arr_off);
    let len = b
        .ins()
        .load(ptr_ty, MachMemFlags::trusted(), view_ptr, ptr_bytes);

    let idx32 = b.ins().ireduce(types::I32, key);
    let idx = b.ins().sextend(ptr_ty, idx32);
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
    emit_exc_check(b, res, exc_block);
    b.ins().jump(merge_blk, &[]);

    b.switch_to_block(merge_blk);
}

#[inline]
fn instr_jump_target(instr: Instr) -> Option<u32> {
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
    roots: &RootFrame,
    ctx: Value,
    a: Value,
    c: Value,
    op: FloatArithOp,
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let both = emit_both_numbers(b, a, c);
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
    roots.spill_if_object(b, &[a, c]);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_float_arith_imm(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
    ctx: Value,
    a: Value,
    imm: i32,
    is_add: bool,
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
    roots.spill_if_object(b, &[a]);
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_float_neg(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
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
    roots.spill_if_object(b, &[a]);
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_int_rem(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
    ctx: Value,
    a: Value,
    c: Value,
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    let check_blk = b.create_block();
    let div_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let both = emit_both_i32(b, a, c);
    b.ins().brif(both, check_blk, &[], slow_blk, &[]);

    b.switch_to_block(check_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let ci = b.ins().ireduce(types::I32, c);
    let is_zero = b.ins().icmp_imm_s(IntCC::Equal, ci, 0);
    let is_min = b.ins().icmp_imm_s(IntCC::Equal, ai, i32::MIN as i64);
    let is_neg1 = b.ins().icmp_imm_s(IntCC::Equal, ci, -1);
    let min_neg1 = b.ins().band(is_min, is_neg1);
    let unsafe_div = b.ins().bor(is_zero, min_neg1);
    b.ins().brif(unsafe_div, slow_blk, &[], div_blk, &[]);

    b.switch_to_block(div_blk);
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
    roots.spill_if_object(b, &[a, c]);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_int_arith_binop(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
    ctx: Value,
    a: Value,
    c: Value,
    op: IntArithOp,
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let both = emit_both_i32(b, a, c);
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let ci = b.ins().ireduce(types::I32, c);
    let (res_i32, ovf) = match op {
        IntArithOp::Add => b.ins().sadd_overflow(ai, ci),
        IntArithOp::Sub => b.ins().ssub_overflow(ai, ci),
        IntArithOp::Mul => {
            let (prod, mut overflow) = b.ins().smul_overflow(ai, ci);
            let is_zero = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
            let neg_bits = b.ins().bor(ai, ci);
            let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, neg_bits, 0);
            let neg_zero = b.ins().band(is_zero, any_neg);
            overflow = b.ins().bor(overflow, neg_zero);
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

    b.switch_to_block(slow_blk);
    roots.spill_if_object(b, &[a, c]);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

#[allow(clippy::too_many_arguments)]
fn emit_int_arith_imm(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
    ctx: Value,
    a: Value,
    imm: i32,
    is_add: bool,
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

    b.switch_to_block(slow_blk);
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    roots.spill_if_object(b, &[a]);
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_int_inc_dec(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
    ctx: Value,
    a: Value,
    is_inc: bool,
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

    b.switch_to_block(slow_blk);
    roots.spill_if_object(b, &[a]);
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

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
    roots: &RootFrame,
    ctx: Value,
    a: Value,
    c: Value,
    op: BitOp,
    slow_fn: FuncRef,
    exc_block: Block,
) -> Value {
    let fast_blk = b.create_block();
    let f64_check_blk = b.create_block();
    let f64_fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let both = emit_both_i32(b, a, c);
    b.ins().brif(both, fast_blk, &[], f64_check_blk, &[]);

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

    // Fast path for `(f64_expr) | 0` (common after i32 overflow in integer-masked loops):
    // when `a` is a finite f64 within `[-2^62, 2^62]` and `c` is `i32`, `trunc(a) as i64 as i32`
    // matches ECMA-262 `ToInt32` exactly with zero C calls.
    b.switch_to_block(f64_check_blk);
    let a_is_f64 = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedLessThan, a, INT_TAG as i64);
    let c_is_i32 = emit_is_i32(b, c);
    let f64_i32 = b.ins().band(a_is_f64, c_is_i32);
    let range_blk = b.create_block();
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

    b.switch_to_block(slow_blk);
    roots.spill_if_object(b, &[a, c]);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_bitnot_fast(
    b: &mut FunctionBuilder<'_>,
    roots: &RootFrame,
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
    roots.spill_if_object(b, &[a]);
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let slow_res = b.inst_results(call)[0];
    emit_exc_check(b, slow_res, exc_block);
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_float_cmp(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    fcc: FloatCC,
    slow_fn: FuncRef,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let both = emit_both_numbers(b, a, c);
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

fn emit_float_lt_imm(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    imm: i32,
    slow_fn: FuncRef,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let is_num = emit_is_number(b, a);
    b.ins().brif(is_num, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let af = emit_number_to_f64(b, a);
    let cf = b.ins().f64const(f64::from(imm));
    let cmp = b.ins().fcmp(FloatCC::LessThan, af, cf);
    b.ins().jump(merge_blk, &[cmp.into()]);

    b.switch_to_block(slow_blk);
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_int_cmp(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    cc: IntCC,
    slow_fn: FuncRef,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let both = emit_both_i32(b, a, c);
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

fn emit_int_lt_imm(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    imm: i32,
    slow_fn: FuncRef,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let is_int = emit_is_i32(b, a);
    b.ins().brif(is_int, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let ai = b.ins().ireduce(types::I32, a);
    let cmp = b.ins().icmp_imm_s(IntCC::SignedLessThan, ai, imm as i64);
    b.ins().jump(merge_blk, &[cmp.into()]);

    b.switch_to_block(slow_blk);
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let rv = b.inst_results(call)[0];
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_strict_eq(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    slow_fn: FuncRef,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let both = emit_both_i32(b, a, c);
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

fn emit_to_bool(b: &mut FunctionBuilder<'_>, ctx: Value, val: Value, slow_fn: FuncRef) -> Value {
    let int_blk = b.create_block();
    let check_bool_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);

    let is_int = emit_is_i32(b, val);
    b.ins().brif(is_int, int_blk, &[], check_bool_blk, &[]);

    b.switch_to_block(int_blk);
    let i = b.ins().ireduce(types::I32, val);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, i, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(check_bool_blk);
    let masked = b.ins().band_imm_s(val, !1i64);
    let is_bool = b
        .ins()
        .icmp_imm_s(IntCC::Equal, masked, JsValue::FALSE.raw_bits() as i64);
    let bool_blk = b.create_block();
    b.ins().brif(is_bool, bool_blk, &[], slow_blk, &[]);

    b.switch_to_block(bool_blk);
    let bit0 = b.ins().band_imm_s(val, 1);
    let bval = b.ins().icmp_imm_s(IntCC::NotEqual, bit0, 0);
    b.ins().jump(merge_blk, &[bval.into()]);

    b.switch_to_block(slow_blk);
    let call = b.ins().call(slow_fn, &[ctx, val]);
    let rv = b.inst_results(call)[0];
    let res = b.ins().icmp_imm_s(IntCC::NotEqual, rv, 0);
    b.ins().jump(merge_blk, &[res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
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
