//! Cranelift IR lowering from SJE register bytecode to native machine code.

use std::collections::BTreeMap;

use cranelift_codegen::{
    Context,
    ir::{
        AbiParam, Block, FuncRef, InstBuilder, MachMemFlags, StackSlot, StackSlotData,
        StackSlotKind, Value, condcodes::IntCC, types,
    },
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::{FuncId as ClFuncId, Linkage, Module};
use sje_compiler::{CompiledModule, ConstValue, FunctionProto, Instr};
use sje_value::{INT_TAG, JsValue, TAG_MASK};

use crate::rt_helpers::EXCEPTION_SENTINEL;

/// Maximum fixed parameter count for direct-register native ABI.
pub const MAX_DIRECT_ARITY: u16 = 4;

/// Returns `true` if `proto` can be compiled directly to Cranelift native code.
pub fn is_native_eligible(module: &CompiledModule, proto: &FunctionProto) -> bool {
    if !proto.handlers.is_empty()
        || proto.num_local_cells > 0
        || !proto.upvalues.is_empty()
        || proto.has_rest
        || proto.arity > MAX_DIRECT_ARITY
    {
        return false;
    }
    for instr in &proto.code {
        if let Instr::MakeClosure { proto_id, .. } = *instr
            && !module.functions[proto_id as usize].upvalues.is_empty()
        {
            return false;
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
    to_number: ClFuncId,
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
    delete_elem: ClFuncId,
    object_keys: ClFuncId,
    set_proto: ClFuncId,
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
        to_number: decl(module, "sje_rt_to_number", &[ptr_ty, i64t], Some(i64t))?,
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
        array_spread: decl(module, "sje_rt_array_spread", &[ptr_ty, i64t, i64t], None)?,
        object_spread: decl(module, "sje_rt_object_spread", &[ptr_ty, i64t, i64t], None)?,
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
        delete_elem: decl(
            module,
            "sje_rt_delete_elem",
            &[ptr_ty, i64t, i64t],
            Some(i64t),
        )?,
        object_keys: decl(module, "sje_rt_object_keys", &[ptr_ty, i64t], Some(i64t))?,
        set_proto: decl(module, "sje_rt_set_proto", &[ptr_ty, i64t, i64t], None)?,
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

    // Pass 1: Declare every eligible function so mutual/self recursion resolves directly.
    let mut fn_ids: Vec<Option<ClFuncId>> = vec![None; compiled.functions.len()];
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
    }

    // Pass 2: Lower each eligible function to Cranelift IR and define it.
    let mut ctx = cl_module.make_context();
    let mut fb_ctx = FunctionBuilderContext::new();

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

#[allow(clippy::too_many_arguments)]
fn lower_function<M: Module>(
    compiled: &CompiledModule,
    proto_id: u32,
    proto: &FunctionProto,
    fn_ids: &[Option<ClFuncId>],
    helpers: &HelperIds,
    cl_module: &mut M,
    ctx: &mut Context,
    fb_ctx: &mut FunctionBuilderContext,
    ptr_ty: types::Type,
) {
    let mut b = FunctionBuilder::new(&mut ctx.func, fb_ctx);

    // Import helpers & direct-call callees into this function.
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
    let h_to_number = cl_module.declare_func_in_func(helpers.to_number, b.func);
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
    let h_delete_elem = cl_module.declare_func_in_func(helpers.delete_elem, b.func);
    let h_object_keys = cl_module.declare_func_in_func(helpers.object_keys, b.func);
    let h_set_proto = cl_module.declare_func_in_func(helpers.set_proto, b.func);
    let h_make_closure = cl_module.declare_func_in_func(helpers.make_closure, b.func);
    let h_call = cl_module.declare_func_in_func(helpers.call, b.func);
    let h_call_method = cl_module.declare_func_in_func(helpers.call_method, b.func);
    let h_call_known = cl_module.declare_func_in_func(helpers.call_known, b.func);
    let h_call_spread = cl_module.declare_func_in_func(helpers.call_spread, b.func);
    let h_construct = cl_module.declare_func_in_func(helpers.construct, b.func);
    let h_throw = cl_module.declare_func_in_func(helpers.throw, b.func);

    let mut direct_refs: Vec<Option<FuncRef>> = vec![None; fn_ids.len()];
    for (idx, &opt_fid) in fn_ids.iter().enumerate() {
        if let Some(fid) = opt_fid {
            direct_refs[idx] = Some(cl_module.declare_func_in_func(fid, b.func));
        }
    }

    // Determine max args buffer needed for call/array instructions.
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

    // Collect all jump target PCs and create blocks.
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
    // Shared exception-return block.
    let exc_block = b.create_block();

    b.append_block_params_for_function_params(entry_block);
    b.switch_to_block(entry_block);

    let entry_params = b.block_params(entry_block).to_vec();
    let ctx_val = entry_params[0];
    let this_val = entry_params[1];

    // Declare Cranelift SSA variables for every bytecode register.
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

    // Offset of `consts_ptr` inside `AotContext` (3rd pointer field: offset = 2 * ptr_bytes).
    let ptr_bytes = ptr_ty.bytes() as i32;
    let consts_ptr_offset = 2 * ptr_bytes;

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
                    ConstValue::Str(_) => {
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
                let res = emit_int_arith_binop(&mut b, ctx_val, a, c, IntArithOp::Add, h_add);
                b.def_var(vars[dst as usize], res);
            }
            Instr::AddIntImm { dst, lhs, imm } => {
                let a = b.use_var(vars[lhs as usize]);
                let res = emit_int_arith_imm(&mut b, ctx_val, a, imm as i32, true, h_add);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Sub { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_int_arith_binop(&mut b, ctx_val, a, c, IntArithOp::Sub, h_sub);
                b.def_var(vars[dst as usize], res);
            }
            Instr::SubIntImm { dst, lhs, imm } => {
                let a = b.use_var(vars[lhs as usize]);
                let res = emit_int_arith_imm(&mut b, ctx_val, a, imm as i32, false, h_sub);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Mul { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_int_arith_binop(&mut b, ctx_val, a, c, IntArithOp::Mul, h_mul);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Div { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let call = b.ins().call(h_div, &[ctx_val, a, c]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::Rem { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let call = b.ins().call(h_rem, &[ctx_val, a, c]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::Pow { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let call = b.ins().call(h_pow, &[ctx_val, a, c]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::Neg { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let call = b.ins().call(h_neg, &[ctx_val, a]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::BitNot { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let res = emit_bitnot_fast(&mut b, ctx_val, a, h_bit_not);
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitAnd { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_bit_binop(&mut b, ctx_val, a, c, BitOp::And, h_bit_and);
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitOr { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_bit_binop(&mut b, ctx_val, a, c, BitOp::Or, h_bit_or);
                b.def_var(vars[dst as usize], res);
            }
            Instr::BitXor { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_bit_binop(&mut b, ctx_val, a, c, BitOp::Xor, h_bit_xor);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Shl { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_bit_binop(&mut b, ctx_val, a, c, BitOp::Shl, h_shl);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Shr { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let res = emit_bit_binop(&mut b, ctx_val, a, c, BitOp::Shr, h_shr);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ushr { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let call = b.ins().call(h_ushr, &[ctx_val, a, c]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
            }
            Instr::Inc { reg } => {
                let a = b.use_var(vars[reg as usize]);
                let res = emit_int_arith_imm(&mut b, ctx_val, a, 1, true, h_add);
                b.def_var(vars[reg as usize], res);
            }
            Instr::Dec { reg } => {
                let a = b.use_var(vars[reg as usize]);
                let res = emit_int_arith_imm(&mut b, ctx_val, a, 1, false, h_sub);
                b.def_var(vars[reg as usize], res);
            }
            Instr::ToNumber { dst, src } => {
                let a = b.use_var(vars[src as usize]);
                let call = b.ins().call(h_to_number, &[ctx_val, a]);
                b.def_var(vars[dst as usize], b.inst_results(call)[0]);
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
                let cond = emit_int_cmp(&mut b, ctx_val, a, c, IntCC::SignedLessThan, h_lt);
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Le { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = emit_int_cmp(&mut b, ctx_val, a, c, IntCC::SignedLessThanOrEqual, h_le);
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Gt { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = emit_int_cmp(&mut b, ctx_val, c, a, IntCC::SignedLessThan, h_lt);
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Ge { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = emit_int_cmp(&mut b, ctx_val, c, a, IntCC::SignedLessThanOrEqual, h_le);
                let res = bool_to_jsval(&mut b, cond);
                b.def_var(vars[dst as usize], res);
            }
            Instr::In { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let call = b.ins().call(h_in, &[ctx_val, a, c]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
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
                let cond = emit_int_cmp(&mut b, ctx_val, a, c, IntCC::SignedLessThan, h_lt);
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(cond, fall, &[], tgt, &[]);
                b.switch_to_block(fall);
            }
            Instr::LeJumpFalse { lhs, rhs, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let c = b.use_var(vars[rhs as usize]);
                let cond = emit_int_cmp(&mut b, ctx_val, a, c, IntCC::SignedLessThanOrEqual, h_le);
                let tgt = pc_blocks[&(target as usize)];
                let fall = b.create_block();
                b.ins().brif(cond, fall, &[], tgt, &[]);
                b.switch_to_block(fall);
            }
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                let a = b.use_var(vars[lhs as usize]);
                let cond = emit_int_lt_imm(&mut b, ctx_val, a, imm as i32, h_lt);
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
                b.ins().call(h_array_spread, &[ctx_val, a, s]);
            }
            Instr::ObjectSpread { obj, src } => {
                let o = b.use_var(vars[obj as usize]);
                let s = b.use_var(vars[src as usize]);
                b.ins().call(h_object_spread, &[ctx_val, o, s]);
            }
            Instr::GetProp { dst, obj, key, ic } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.ins().iconst(types::I32, key as i64);
                let p = b.ins().iconst(types::I32, proto_id as i64);
                let ic_v = b.ins().iconst(types::I32, ic as i64);
                let call = b.ins().call(h_get_prop, &[ctx_val, o, k, p, ic_v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetProp { obj, key, val, ic } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.ins().iconst(types::I32, key as i64);
                let v = b.use_var(vars[val as usize]);
                let p = b.ins().iconst(types::I32, proto_id as i64);
                let ic_v = b.ins().iconst(types::I32, ic as i64);
                let call = b.ins().call(h_set_prop, &[ctx_val, o, k, v, p, ic_v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::GetElem { dst, obj, key } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let call = b.ins().call(h_get_elem, &[ctx_val, o, k]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::SetElem { obj, key, val } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
                let v = b.use_var(vars[val as usize]);
                let call = b.ins().call(h_set_elem, &[ctx_val, o, k, v]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
            }
            Instr::DeleteElem { dst, obj, key } => {
                let o = b.use_var(vars[obj as usize]);
                let k = b.use_var(vars[key as usize]);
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
                    // DIRECT NATIVE CALL in CPU registers!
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
                    let call = b.ins().call(callee_ref, &call_args);
                    let res = b.inst_results(call)[0];
                    emit_exc_check(&mut b, res, exc_block);
                    b.def_var(vars[dst as usize], res);
                } else {
                    let ptr =
                        store_args_to_slot(&mut b, args_slot, &vars, args_start, argc, ptr_ty);
                    let pid = b.ins().iconst(types::I32, target_proto as i64);
                    let cnt = b.ins().iconst(types::I32, argc as i64);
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
                let call = b.ins().call(h_construct, &[ctx_val, c, ptr, cnt]);
                let res = b.inst_results(call)[0];
                emit_exc_check(&mut b, res, exc_block);
                b.def_var(vars[dst as usize], res);
            }
            Instr::Return { val } => {
                let v = b.use_var(vars[val as usize]);
                b.ins().return_(&[v]);
                terminated = true;
            }
            Instr::Throw { val } => {
                let v = b.use_var(vars[val as usize]);
                let call = b.ins().call(h_throw, &[ctx_val, v]);
                let res = b.inst_results(call)[0];
                b.ins().return_(&[res]);
                terminated = true;
            }
            Instr::GetUpval { .. }
            | Instr::SetUpval { .. }
            | Instr::GetLocalCell { .. }
            | Instr::SetLocalCell { .. } => {
                unreachable!("upvalue instructions excluded by is_native_eligible")
            }
            Instr::Nop => {}
        }
    }

    if !terminated {
        let u = b
            .ins()
            .iconst(types::I64, JsValue::UNDEFINED.raw_bits() as i64);
        b.ins().return_(&[u]);
    }

    // Emit shared exception return block.
    b.switch_to_block(exc_block);
    let exc_val = b.ins().iconst(types::I64, EXCEPTION_SENTINEL as i64);
    b.ins().return_(&[exc_val]);

    b.seal_all_blocks();
    b.finalize(cl_module.target_config());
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
fn emit_box_i32(b: &mut FunctionBuilder<'_>, v: Value) -> Value {
    let ext = b.ins().uextend(types::I64, v);
    b.ins().bor_imm_s(ext, INT_TAG as i64)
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

fn emit_int_arith_binop(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    op: IntArithOp,
    slow_fn: FuncRef,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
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
            // Guard `-0.0` when multiplying 0 by a negative integer.
            let is_zero = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
            let neg_bits = b.ins().bor(ai, ci);
            let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, neg_bits, 0);
            let neg_zero = b.ins().band(is_zero, any_neg);
            overflow = b.ins().bor(overflow, neg_zero);
            (prod, overflow)
        }
    };
    let ok_blk = b.create_block();
    b.ins().brif(ovf, slow_blk, &[], ok_blk, &[]);

    b.switch_to_block(ok_blk);
    let boxed = emit_box_i32(b, res_i32);
    b.ins().jump(merge_blk, &[boxed.into()]);

    b.switch_to_block(slow_blk);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_int_arith_imm(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    imm: i32,
    is_add: bool,
    slow_fn: FuncRef,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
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
    b.ins().brif(ovf, slow_blk, &[], ok_blk, &[]);

    b.switch_to_block(ok_blk);
    let boxed = emit_box_i32(b, res_i32);
    b.ins().jump(merge_blk, &[boxed.into()]);

    b.switch_to_block(slow_blk);
    let boxed_imm = b
        .ins()
        .iconst(types::I64, JsValue::from_i32(imm).raw_bits() as i64);
    let call = b.ins().call(slow_fn, &[ctx, a, boxed_imm]);
    let slow_res = b.inst_results(call)[0];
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

fn emit_bit_binop(
    b: &mut FunctionBuilder<'_>,
    ctx: Value,
    a: Value,
    c: Value,
    op: BitOp,
    slow_fn: FuncRef,
) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I64);

    let both = emit_both_i32(b, a, c);
    b.ins().brif(both, fast_blk, &[], slow_blk, &[]);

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

    b.switch_to_block(slow_blk);
    let call = b.ins().call(slow_fn, &[ctx, a, c]);
    let slow_res = b.inst_results(call)[0];
    b.ins().jump(merge_blk, &[slow_res.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

fn emit_bitnot_fast(b: &mut FunctionBuilder<'_>, ctx: Value, a: Value, slow_fn: FuncRef) -> Value {
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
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
    let call = b.ins().call(slow_fn, &[ctx, a]);
    let slow_res = b.inst_results(call)[0];
    b.ins().jump(merge_blk, &[slow_res.into()]);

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
