//! Compact 8-byte VM instruction stream lowered at prepare time from
//! [`sje_compiler::Instr`].
//!
//! Lowering keeps a strict 1-to-1 PC correspondence with `FunctionProto::code`
//! (`packed[..proto.code.len()]` matches `proto.code` index-for-index, followed
//! by a trailing [`OP_ORIG`] sentinel at index `proto.code.len()`) so all jump
//! targets, exception handlers, generator return handlers, and suspended
//! generator PCs work unchanged while enabling unchecked bytecode fetch.

use sje_compiler::{FunctionProto, Instr};
use sje_value::StrId;
use smallvec::SmallVec;

/// Compact 8-byte VM instruction: `op: u8 | a: u8 | b: u8 | c: u8 | d: u32`.
///
/// Eight instructions fit in a single 64-byte cache line and index via `pc << 3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct PackedInstr(u64);

const _: () = assert!(std::mem::size_of::<PackedInstr>() == 8);

// Dense contiguous fast opcodes (0..=88) for a compact jump table.
pub(crate) const OP_NOP: u8 = 0;
pub(crate) const OP_LOAD_CONST: u8 = 1;
pub(crate) const OP_LOAD_INT: u8 = 2;
pub(crate) const OP_LOAD_UNDEF: u8 = 3;
pub(crate) const OP_LOAD_NULL: u8 = 4;
pub(crate) const OP_LOAD_TRUE: u8 = 5;
pub(crate) const OP_LOAD_FALSE: u8 = 6;
pub(crate) const OP_LOAD_THIS: u8 = 7;
pub(crate) const OP_MOVE: u8 = 8;

pub(crate) const OP_GET_GLOBAL: u8 = 9;
pub(crate) const OP_SET_GLOBAL: u8 = 10;
pub(crate) const OP_GET_LOCAL_CELL: u8 = 11;
pub(crate) const OP_SET_LOCAL_CELL: u8 = 12;
pub(crate) const OP_GET_UPVAL: u8 = 13;
pub(crate) const OP_SET_UPVAL: u8 = 14;

pub(crate) const OP_ADD: u8 = 15;
pub(crate) const OP_ADD_INT_IMM: u8 = 16;
pub(crate) const OP_SUB: u8 = 17;
pub(crate) const OP_SUB_INT_IMM: u8 = 18;
pub(crate) const OP_MUL: u8 = 19;
pub(crate) const OP_DIV: u8 = 20;
pub(crate) const OP_REM: u8 = 21;
pub(crate) const OP_NEG: u8 = 22;
pub(crate) const OP_BIT_NOT: u8 = 23;
pub(crate) const OP_BIT_AND: u8 = 24;
pub(crate) const OP_BIT_OR: u8 = 25;
pub(crate) const OP_BIT_XOR: u8 = 26;
pub(crate) const OP_SHL: u8 = 27;
pub(crate) const OP_SHR: u8 = 28;
pub(crate) const OP_USHR: u8 = 29;
pub(crate) const OP_INC: u8 = 30;
pub(crate) const OP_DEC: u8 = 31;
pub(crate) const OP_NOT: u8 = 32;

pub(crate) const OP_STRICT_EQ: u8 = 33;
pub(crate) const OP_STRICT_NE: u8 = 34;
pub(crate) const OP_EQ: u8 = 35;
pub(crate) const OP_NE: u8 = 36;
pub(crate) const OP_LT: u8 = 37;
pub(crate) const OP_LE: u8 = 38;
pub(crate) const OP_GT: u8 = 39;
pub(crate) const OP_GE: u8 = 40;

pub(crate) const OP_JUMP_FWD: u8 = 41;
pub(crate) const OP_JUMP_BACK: u8 = 42;
pub(crate) const OP_JUMP_IF_FALSE_FWD: u8 = 43;
pub(crate) const OP_JUMP_IF_FALSE_BACK: u8 = 44;
pub(crate) const OP_JUMP_IF_TRUE_FWD: u8 = 45;
pub(crate) const OP_JUMP_IF_TRUE_BACK: u8 = 46;
pub(crate) const OP_JUMP_IF_NULLISH_FWD: u8 = 47;
pub(crate) const OP_JUMP_IF_NULLISH_BACK: u8 = 48;
pub(crate) const OP_JUMP_IF_NOT_NULLISH_FWD: u8 = 49;
pub(crate) const OP_JUMP_IF_NOT_NULLISH_BACK: u8 = 50;
pub(crate) const OP_LT_JUMP_FALSE_FWD: u8 = 51;
pub(crate) const OP_LT_JUMP_FALSE_BACK: u8 = 52;
pub(crate) const OP_LE_JUMP_FALSE_FWD: u8 = 53;
pub(crate) const OP_LE_JUMP_FALSE_BACK: u8 = 54;
pub(crate) const OP_LT_INT_IMM_JUMP_FALSE_FWD: u8 = 55;
pub(crate) const OP_LT_INT_IMM_JUMP_FALSE_BACK: u8 = 56;
pub(crate) const OP_GT_JUMP_FALSE_FWD: u8 = 57;
pub(crate) const OP_GT_JUMP_FALSE_BACK: u8 = 58;
pub(crate) const OP_GT_INT_IMM_JUMP_FALSE_FWD: u8 = 59;
pub(crate) const OP_GT_INT_IMM_JUMP_FALSE_BACK: u8 = 60;
pub(crate) const OP_GE_JUMP_FALSE_FWD: u8 = 61;
pub(crate) const OP_GE_JUMP_FALSE_BACK: u8 = 62;

pub(crate) const OP_NEW_OBJECT: u8 = 63;
pub(crate) const OP_NEW_ARRAY: u8 = 64;
pub(crate) const OP_ARRAY_PUSH: u8 = 65;
pub(crate) const OP_GET_PROP: u8 = 66;
pub(crate) const OP_GET_LENGTH: u8 = 67;
pub(crate) const OP_SET_PROP: u8 = 68;
pub(crate) const OP_GET_ELEM: u8 = 69;
pub(crate) const OP_SET_ELEM: u8 = 70;
pub(crate) const OP_DEFINE_OWN_PROP: u8 = 71;

pub(crate) const OP_CALL_SELF: u8 = 72;
pub(crate) const OP_CALL_KNOWN: u8 = 73;
pub(crate) const OP_CALL: u8 = 74;
pub(crate) const OP_CALL_PUSH_1: u8 = 75;
pub(crate) const OP_CALL_METHOD: u8 = 76;
pub(crate) const OP_CONSTRUCT: u8 = 77;
pub(crate) const OP_RETURN: u8 = 78;
pub(crate) const OP_SLOW: u8 = 79;
pub(crate) const OP_MUL_INT_IMM: u8 = 80;
pub(crate) const OP_REM_INT_IMM: u8 = 81;
pub(crate) const OP_SHR_INT_IMM: u8 = 82;
pub(crate) const OP_BIT_OR_INT_IMM: u8 = 83;
pub(crate) const OP_INC_LT_BACK: u8 = 84;
pub(crate) const OP_INC_LE_BACK: u8 = 85;
pub(crate) const OP_INC_LT_INT_IMM_BACK: u8 = 86;
pub(crate) const OP_ADD_LE_BACK: u8 = 87;
pub(crate) const OP_ADD_UPVAL_INT_IMM: u8 = 88;
/// `CoerceThis`: falls back to the original instruction only when `this` is not an object.
pub(crate) const OP_COERCE_THIS: u8 = 89;
/// `regs[a] = EMPTY` (the uninitialized sentinel of a lexical binding).
pub(crate) const OP_LOAD_EMPTY: u8 = 190;
/// Falls back to `Instr::CheckTdz`, which throws, when `regs[a]` is `EMPTY`.
pub(crate) const OP_CHECK_TDZ: u8 = 191;
/// `ToElemKey`: falls back to the original instruction only when the key is an
/// object and the base is not `null` or `undefined`.
pub(crate) const OP_TO_ELEM_KEY: u8 = 200;
/// `ForInHas` with the state, object, and key registers in `a`, `b`, and `c`, and the
/// index register in `d`.
pub(crate) const OP_FOR_IN_HAS: u8 = 230;

/// Escape opcode for cold or wide instructions; dispatched via the default arm.
pub(crate) const OP_ORIG: u8 = 255;

impl PackedInstr {
    #[inline(always)]
    pub(crate) const fn new(op: u8, a: u8, b: u8, c: u8, d: u32) -> Self {
        Self(
            (op as u64)
                | ((a as u64) << 8)
                | ((b as u64) << 16)
                | ((c as u64) << 24)
                | ((d as u64) << 32),
        )
    }

    #[inline(always)]
    pub(crate) const fn with_bc_i16(op: u8, a: u8, imm: i16, d: u32) -> Self {
        let bc = imm as u16;
        Self((op as u64) | ((a as u64) << 8) | ((bc as u64) << 16) | ((d as u64) << 32))
    }

    #[inline(always)]
    pub(crate) const fn nop() -> Self {
        Self::new(OP_NOP, 0, 0, 0, 0)
    }

    #[inline(always)]
    pub(crate) const fn orig(pc: u32) -> Self {
        Self::new(OP_ORIG, 0, 0, 0, pc)
    }

    #[inline(always)]
    pub(crate) const fn op(self) -> u8 {
        self.0 as u8
    }

    #[inline(always)]
    pub(crate) const fn a(self) -> u8 {
        (self.0 >> 8) as u8
    }

    #[inline(always)]
    pub(crate) const fn b(self) -> u8 {
        (self.0 >> 16) as u8
    }

    #[inline(always)]
    pub(crate) const fn c(self) -> u8 {
        (self.0 >> 24) as u8
    }

    #[inline(always)]
    pub(crate) const fn d(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline(always)]
    pub(crate) const fn d_i32(self) -> i32 {
        (self.0 >> 32) as i32
    }

    #[inline(always)]
    pub(crate) const fn bc_i16(self) -> i16 {
        (self.0 >> 16) as i16
    }
}

#[inline(always)]
fn fit_reg(reg: u16, num_regs: usize) -> Option<u8> {
    if (reg as usize) < num_regs {
        u8::try_from(reg).ok()
    } else {
        None
    }
}

/// Lowers `func.code` into a 1-to-1 vector of 8-byte [`PackedInstr`]s with a
/// trailing [`OP_ORIG`] sentinel at index `func.code.len()`, applying
/// prepare-time specialization and conservative compare-branch fusion.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_function(
    func: &FunctionProto,
    cur_proto_id: u32,
    cur_is_simple: bool,
    cur_init_regs: u16,
    funcs_len: usize,
    str_ids: &[StrId],
    consts_len: usize,
    length_key: StrId,
    push_key: StrId,
) -> Vec<PackedInstr> {
    let code = &func.code;
    let len = code.len();
    if len == 0 {
        return vec![PackedInstr::orig(0)];
    }

    let mut is_target_stack = [false; 257];
    let mut is_target_heap = Vec::new();
    let is_target: &mut [bool] = if len < is_target_stack.len() {
        &mut is_target_stack[..len + 1]
    } else {
        is_target_heap.resize(len + 1, false);
        &mut is_target_heap
    };
    mark_targets(func, is_target);

    let num_regs = func.num_regs as usize;
    let arity = func.arity as usize;
    let ic_count = func.ic_count as usize;
    let str_len = str_ids.len();

    let mut out = Vec::with_capacity(len + 1);
    let mut dead_query = DeadRegQuery::new();
    let mut i = 0usize;
    while i < len {
        // 3-instruction fusion:
        //   LoadInt { dst: tmp, imm }
        //   Gt { dst: cond, lhs, rhs: tmp }
        //   JumpIfFalse { cond, target }
        // -> OP_GT_INT_IMM_JUMP_FALSE_{FWD,BACK} + OP_NOP + OP_NOP
        if let Instr::LoadInt { dst: tmp, imm } = code[i]
            && i + 2 < len
            && !is_target[i + 1]
            && !is_target[i + 2]
            && let Instr::Gt {
                dst: cond,
                lhs,
                rhs,
            } = code[i + 1]
            && rhs == tmp
            && lhs != tmp
            && let Instr::JumpIfFalse {
                cond: jcond,
                target,
            } = code[i + 2]
            && jcond == cond
            && (target as usize) < len
            && let Ok(imm16) = i16::try_from(imm)
            && let Some(lhs_u8) = fit_reg(lhs, num_regs)
            && dead_query.is_reg_dead_from(func, cond, i + 3, target as usize)
            && (tmp == cond || dead_query.is_reg_dead_from(func, tmp, i + 3, target as usize))
        {
            let op = if (target as usize) <= i {
                OP_GT_INT_IMM_JUMP_FALSE_BACK
            } else {
                OP_GT_INT_IMM_JUMP_FALSE_FWD
            };
            out.push(PackedInstr::with_bc_i16(op, lhs_u8, imm16, target));
            out.push(PackedInstr::nop());
            out.push(PackedInstr::nop());
            i += 3;
            continue;
        }

        // Immediate integer arithmetic fusion from `LoadInt { dst: tmp, imm }`:
        //   LoadInt + {Mul, Rem, Shr, BitOr} (and optional dead-dst Move after BitOr)
        if let Instr::LoadInt { dst: tmp, imm } = code[i]
            && i + 1 < len
            && !is_target[i + 1]
        {
            match code[i + 1] {
                Instr::Mul { dst, lhs, rhs }
                    if (rhs == tmp && lhs != tmp) || (lhs == tmp && rhs != tmp) =>
                {
                    let other = if rhs == tmp { lhs } else { rhs };
                    if let (Some(dst_u8), Some(other_u8)) =
                        (fit_reg(dst, num_regs), fit_reg(other, num_regs))
                        && (tmp == dst || dead_query.is_reg_dead_from(func, tmp, i + 2, i + 2))
                    {
                        out.push(PackedInstr::new(
                            OP_MUL_INT_IMM,
                            dst_u8,
                            other_u8,
                            0,
                            imm as u32,
                        ));
                        out.push(PackedInstr::nop());
                        i += 2;
                        continue;
                    }
                }
                Instr::Rem { dst, lhs, rhs } if rhs == tmp && lhs != tmp && imm > 0 => {
                    if let (Some(dst_u8), Some(lhs_u8)) =
                        (fit_reg(dst, num_regs), fit_reg(lhs, num_regs))
                        && (tmp == dst || dead_query.is_reg_dead_from(func, tmp, i + 2, i + 2))
                    {
                        out.push(PackedInstr::new(
                            OP_REM_INT_IMM,
                            dst_u8,
                            lhs_u8,
                            0,
                            imm as u32,
                        ));
                        out.push(PackedInstr::nop());
                        i += 2;
                        continue;
                    }
                }
                Instr::Shr { dst, lhs, rhs } if rhs == tmp && lhs != tmp => {
                    if let (Some(dst_u8), Some(lhs_u8)) =
                        (fit_reg(dst, num_regs), fit_reg(lhs, num_regs))
                        && (tmp == dst || dead_query.is_reg_dead_from(func, tmp, i + 2, i + 2))
                    {
                        out.push(PackedInstr::new(
                            OP_SHR_INT_IMM,
                            dst_u8,
                            lhs_u8,
                            0,
                            (imm as u32) & 0x1f,
                        ));
                        out.push(PackedInstr::nop());
                        i += 2;
                        continue;
                    }
                }
                Instr::BitOr { dst, lhs, rhs }
                    if (rhs == tmp && lhs != tmp) || (lhs == tmp && rhs != tmp) =>
                {
                    let other = if rhs == tmp { lhs } else { rhs };
                    // Try 3-instruction fusion first: LoadInt + BitOr + Move (dead tmp & dst).
                    if i + 2 < len
                        && !is_target[i + 2]
                        && let Instr::Move {
                            dst: move_dst,
                            src: move_src,
                        } = code[i + 2]
                        && move_src == dst
                        && let (Some(dst_u8), Some(other_u8)) =
                            (fit_reg(move_dst, num_regs), fit_reg(other, num_regs))
                        && (tmp == move_dst || dead_query.is_reg_dead_from(func, tmp, i + 3, i + 3))
                        && (dst == move_dst || dead_query.is_reg_dead_from(func, dst, i + 3, i + 3))
                    {
                        out.push(PackedInstr::new(
                            OP_BIT_OR_INT_IMM,
                            dst_u8,
                            other_u8,
                            2,
                            imm as u32,
                        ));
                        out.push(PackedInstr::nop());
                        out.push(PackedInstr::nop());
                        i += 3;
                        continue;
                    }
                    if let (Some(dst_u8), Some(other_u8)) =
                        (fit_reg(dst, num_regs), fit_reg(other, num_regs))
                        && (tmp == dst || dead_query.is_reg_dead_from(func, tmp, i + 2, i + 2))
                    {
                        out.push(PackedInstr::new(
                            OP_BIT_OR_INT_IMM,
                            dst_u8,
                            other_u8,
                            1,
                            imm as u32,
                        ));
                        out.push(PackedInstr::nop());
                        i += 2;
                        continue;
                    }
                }
                _ => {}
            }
        }

        // Loop-tail superinstructions:
        // 3-instruction inc-tail (`Move(dead) + Inc + Jump(header)` or `Inc + Move(dead) + Jump(header)`)
        // fused with loop header `LtJumpFalse`, `LeJumpFalse`, or `LtIntImmJumpFalse`.
        if i + 2 < len
            && !is_target[i + 1]
            && !is_target[i + 2]
            && let Instr::Jump { target: header } = code[i + 2]
            && (header as usize) < i
            && (header as usize) + 1 < len
        {
            let inc_tail = match (code[i], code[i + 1]) {
                (Instr::Move { dst: tmp, src }, Instr::Inc { reg }) if src == reg && tmp != reg => {
                    Some((reg, tmp))
                }
                (Instr::Inc { reg }, Instr::Move { dst: tmp, src }) if src == reg && tmp != reg => {
                    Some((reg, tmp))
                }
                _ => None,
            };
            if let Some((reg, tmp)) = inc_tail {
                let exit_pc = i + 3;
                let header_idx = header as usize;
                match code[header_idx] {
                    Instr::LtJumpFalse { lhs, rhs, target }
                        if lhs == reg
                            && rhs != reg
                            && tmp != rhs
                            && target as usize == exit_pc
                            && let (Some(reg_u8), Some(rhs_u8)) =
                                (fit_reg(reg, num_regs), fit_reg(rhs, num_regs))
                            && dead_query.is_reg_dead_from(func, tmp, exit_pc, header_idx) =>
                    {
                        out.push(PackedInstr::new(
                            OP_INC_LT_BACK,
                            reg_u8,
                            rhs_u8,
                            2,
                            header + 1,
                        ));
                        out.push(PackedInstr::nop());
                        out.push(PackedInstr::nop());
                        i += 3;
                        continue;
                    }
                    Instr::LeJumpFalse { lhs, rhs, target }
                        if lhs == reg
                            && rhs != reg
                            && tmp != rhs
                            && target as usize == exit_pc
                            && let (Some(reg_u8), Some(rhs_u8)) =
                                (fit_reg(reg, num_regs), fit_reg(rhs, num_regs))
                            && dead_query.is_reg_dead_from(func, tmp, exit_pc, header_idx) =>
                    {
                        out.push(PackedInstr::new(
                            OP_INC_LE_BACK,
                            reg_u8,
                            rhs_u8,
                            2,
                            header + 1,
                        ));
                        out.push(PackedInstr::nop());
                        out.push(PackedInstr::nop());
                        i += 3;
                        continue;
                    }
                    Instr::LtIntImmJumpFalse { lhs, imm, target }
                        if lhs == reg
                            && target as usize == exit_pc
                            && let Some(reg_u8) = fit_reg(reg, num_regs)
                            && dead_query.is_reg_dead_from(func, tmp, exit_pc, header_idx) =>
                    {
                        out.push(PackedInstr::with_bc_i16(
                            OP_INC_LT_INT_IMM_BACK,
                            reg_u8,
                            imm,
                            header + 1,
                        ));
                        out.push(PackedInstr::nop());
                        out.push(PackedInstr::nop());
                        i += 3;
                        continue;
                    }
                    _ => {}
                }
            }

            // 3-instruction add-tail:
            //   Add { dst: tmp, lhs, rhs } + Move { dst: var, src: tmp } + Jump { target: header }
            // fused with loop header `LeJumpFalse { lhs: var, rhs: limit, target: i + 3 }`.
            if let (
                Instr::Add { dst: tmp, lhs, rhs },
                Instr::Move {
                    dst: var,
                    src: move_src,
                },
            ) = (code[i], code[i + 1])
                && move_src == tmp
                && (lhs == var || rhs == var)
            {
                let step = if lhs == var { rhs } else { lhs };
                let exit_pc = i + 3;
                let header_idx = header as usize;
                if let Instr::LeJumpFalse {
                    lhs: cmp_lhs,
                    rhs: limit,
                    target,
                } = code[header_idx]
                    && cmp_lhs == var
                    && limit != var
                    && tmp != step
                    && tmp != limit
                    && target as usize == exit_pc
                    && let (Some(var_u8), Some(step_u8), Some(limit_u8)) = (
                        fit_reg(var, num_regs),
                        fit_reg(step, num_regs),
                        fit_reg(limit, num_regs),
                    )
                    && (tmp == var || dead_query.is_reg_dead_from(func, tmp, exit_pc, header_idx))
                {
                    out.push(PackedInstr::new(
                        OP_ADD_LE_BACK,
                        var_u8,
                        step_u8,
                        limit_u8,
                        header + 1,
                    ));
                    out.push(PackedInstr::nop());
                    out.push(PackedInstr::nop());
                    i += 3;
                    continue;
                }
            }
        }

        // 2-instruction inc-tail (`Inc + Jump(header)`) fused with
        // `LtJumpFalse`, `LeJumpFalse`, or `LtIntImmJumpFalse`.
        if let Instr::Inc { reg } = code[i]
            && i + 1 < len
            && !is_target[i + 1]
            && let Instr::Jump { target: header } = code[i + 1]
            && (header as usize) < i
            && (header as usize) + 1 < len
        {
            let exit_pc = i + 2;
            let header_idx = header as usize;
            match code[header_idx] {
                Instr::LtJumpFalse { lhs, rhs, target }
                    if lhs == reg
                        && rhs != reg
                        && target as usize == exit_pc
                        && let (Some(reg_u8), Some(rhs_u8)) =
                            (fit_reg(reg, num_regs), fit_reg(rhs, num_regs)) =>
                {
                    out.push(PackedInstr::new(
                        OP_INC_LT_BACK,
                        reg_u8,
                        rhs_u8,
                        1,
                        header + 1,
                    ));
                    out.push(PackedInstr::nop());
                    i += 2;
                    continue;
                }
                Instr::LeJumpFalse { lhs, rhs, target }
                    if lhs == reg
                        && rhs != reg
                        && target as usize == exit_pc
                        && let (Some(reg_u8), Some(rhs_u8)) =
                            (fit_reg(reg, num_regs), fit_reg(rhs, num_regs)) =>
                {
                    out.push(PackedInstr::new(
                        OP_INC_LE_BACK,
                        reg_u8,
                        rhs_u8,
                        1,
                        header + 1,
                    ));
                    out.push(PackedInstr::nop());
                    i += 2;
                    continue;
                }
                Instr::LtIntImmJumpFalse { lhs, imm, target }
                    if lhs == reg
                        && target as usize == exit_pc
                        && let Some(reg_u8) = fit_reg(reg, num_regs) =>
                {
                    out.push(PackedInstr::with_bc_i16(
                        OP_INC_LT_INT_IMM_BACK,
                        reg_u8,
                        imm,
                        header + 1,
                    ));
                    out.push(PackedInstr::nop());
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        // 2-instruction add-tail:
        //   Add { dst: var, lhs, rhs } + Jump { target: header }
        // fused with loop header `LeJumpFalse { lhs: var, rhs: limit, target: i + 2 }`.
        if let Instr::Add { dst: var, lhs, rhs } = code[i]
            && (lhs == var || rhs == var)
            && i + 1 < len
            && !is_target[i + 1]
            && let Instr::Jump { target: header } = code[i + 1]
            && (header as usize) < i
            && (header as usize) + 1 < len
        {
            let step = if lhs == var { rhs } else { lhs };
            let exit_pc = i + 2;
            let header_idx = header as usize;
            if let Instr::LeJumpFalse {
                lhs: cmp_lhs,
                rhs: limit,
                target,
            } = code[header_idx]
                && cmp_lhs == var
                && limit != var
                && target as usize == exit_pc
                && let (Some(var_u8), Some(step_u8), Some(limit_u8)) = (
                    fit_reg(var, num_regs),
                    fit_reg(step, num_regs),
                    fit_reg(limit, num_regs),
                )
            {
                out.push(PackedInstr::new(
                    OP_ADD_LE_BACK,
                    var_u8,
                    step_u8,
                    limit_u8,
                    header + 1,
                ));
                out.push(PackedInstr::nop());
                i += 2;
                continue;
            }
        }

        // 2-instruction fusion:
        //   Gt { dst: cond, lhs, rhs } + JumpIfFalse { cond, target }
        // -> OP_GT_JUMP_FALSE_{FWD,BACK} + OP_NOP
        if let Instr::Gt {
            dst: cond,
            lhs,
            rhs,
        } = code[i]
            && i + 1 < len
            && !is_target[i + 1]
            && let Instr::JumpIfFalse {
                cond: jcond,
                target,
            } = code[i + 1]
            && jcond == cond
            && (target as usize) < len
            && let (Some(lhs_u8), Some(rhs_u8)) = (fit_reg(lhs, num_regs), fit_reg(rhs, num_regs))
            && dead_query.is_reg_dead_from(func, cond, i + 2, target as usize)
        {
            let op = if (target as usize) <= i {
                OP_GT_JUMP_FALSE_BACK
            } else {
                OP_GT_JUMP_FALSE_FWD
            };
            out.push(PackedInstr::new(op, lhs_u8, rhs_u8, 0, target));
            out.push(PackedInstr::nop());
            i += 2;
            continue;
        }

        // 2-instruction fusion:
        //   Ge { dst: cond, lhs, rhs } + JumpIfFalse { cond, target }
        // -> OP_GE_JUMP_FALSE_{FWD,BACK} + OP_NOP
        if let Instr::Ge {
            dst: cond,
            lhs,
            rhs,
        } = code[i]
            && i + 1 < len
            && !is_target[i + 1]
            && let Instr::JumpIfFalse {
                cond: jcond,
                target,
            } = code[i + 1]
            && jcond == cond
            && (target as usize) < len
            && let (Some(lhs_u8), Some(rhs_u8)) = (fit_reg(lhs, num_regs), fit_reg(rhs, num_regs))
            && dead_query.is_reg_dead_from(func, cond, i + 2, target as usize)
        {
            let op = if (target as usize) <= i {
                OP_GE_JUMP_FALSE_BACK
            } else {
                OP_GE_JUMP_FALSE_FWD
            };
            out.push(PackedInstr::new(op, lhs_u8, rhs_u8, 0, target));
            out.push(PackedInstr::nop());
            i += 2;
            continue;
        }

        // 3-instruction fusion:
        //   GetUpval { dst: r0, idx }
        //   AddIntImm { dst: r1, lhs: r0, imm }
        //   SetUpval { idx, src: r1 }
        // -> OP_ADD_UPVAL_INT_IMM (a = r1, bc = imm, d = idx), followed by
        // normal lowerings of AddIntImm and SetUpval so the slow path can
        // fall back to GetUpval at `i` and resume cleanly at `i + 1`.
        if let Instr::GetUpval { dst: r0, idx } = code[i]
            && i + 2 < len
            && !is_target[i + 1]
            && !is_target[i + 2]
            && let Instr::AddIntImm { dst: r1, lhs, imm } = code[i + 1]
            && lhs == r0
            && let Instr::SetUpval { idx: idx2, src } = code[i + 2]
            && idx2 == idx
            && src == r1
            && (idx as usize) < func.upvalues.len()
            && (r0 as usize) < num_regs
            && let Some(r1_u8) = fit_reg(r1, num_regs)
            && (r0 == r1 || dead_query.is_reg_dead_at(func, r0, i + 3))
        {
            out.push(PackedInstr::with_bc_i16(
                OP_ADD_UPVAL_INT_IMM,
                r1_u8,
                imm,
                idx as u32,
            ));
            out.push(lower_single(
                code[i + 1],
                i + 1,
                len,
                num_regs,
                arity,
                cur_proto_id,
                cur_is_simple,
                cur_init_regs,
                funcs_len,
                ic_count,
                consts_len,
                str_len,
                str_ids,
                length_key,
                push_key,
            ));
            out.push(lower_single(
                code[i + 2],
                i + 2,
                len,
                num_regs,
                arity,
                cur_proto_id,
                cur_is_simple,
                cur_init_regs,
                funcs_len,
                ic_count,
                consts_len,
                str_len,
                str_ids,
                length_key,
                push_key,
            ));
            i += 3;
            continue;
        }

        // Reload forwarding after SetUpval:
        //   SetUpval { idx, src } (at i - 1)
        //   GetUpval { dst, idx } (at i, !is_target[i])
        // -> OP_RETURN(src) + OP_NOP when immediately followed by Return { val: dst },
        //    OP_NOP when dst == src, or OP_MOVE(dst, src) otherwise.
        if i > 0
            && !is_target[i]
            && let Instr::GetUpval { dst, idx } = code[i]
            && let Instr::SetUpval { idx: prev_idx, src } = code[i - 1]
            && prev_idx == idx
            && let (Some(dst_u8), Some(src_u8)) = (fit_reg(dst, num_regs), fit_reg(src, num_regs))
        {
            if i + 1 < len
                && !is_target[i + 1]
                && let Instr::Return { val } = code[i + 1]
                && val == dst
            {
                out.push(PackedInstr::new(OP_RETURN, src_u8, 0, 0, 0));
                out.push(PackedInstr::nop());
                i += 2;
                continue;
            }
            if dst_u8 == src_u8 {
                out.push(PackedInstr::nop());
            } else {
                out.push(PackedInstr::new(OP_MOVE, dst_u8, src_u8, 0, 0));
            }
            i += 1;
            continue;
        }

        let packed = lower_single(
            code[i],
            i,
            len,
            num_regs,
            arity,
            cur_proto_id,
            cur_is_simple,
            cur_init_regs,
            funcs_len,
            ic_count,
            consts_len,
            str_len,
            str_ids,
            length_key,
            push_key,
        );
        out.push(packed);
        i += 1;
    }

    debug_assert_eq!(out.len(), len);
    out.push(PackedInstr::orig(len as u32));
    out
}

#[allow(clippy::too_many_arguments)]
fn lower_single(
    instr: Instr,
    pc: usize,
    code_len: usize,
    num_regs: usize,
    arity: usize,
    cur_proto_id: u32,
    cur_is_simple: bool,
    cur_init_regs: u16,
    funcs_len: usize,
    ic_count: usize,
    consts_len: usize,
    str_len: usize,
    str_ids: &[StrId],
    length_key: StrId,
    push_key: StrId,
) -> PackedInstr {
    let orig = || PackedInstr::orig(pc as u32);

    match instr {
        Instr::Nop => PackedInstr::nop(),
        Instr::LoadConst { dst, idx } => match fit_reg(dst, num_regs) {
            Some(a) if (idx as usize) < consts_len => PackedInstr::new(OP_LOAD_CONST, a, 0, 0, idx),
            _ => orig(),
        },
        Instr::LoadInt { dst, imm } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_LOAD_INT, a, 0, 0, imm as u32),
            None => orig(),
        },
        Instr::LoadUndef { dst } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_LOAD_UNDEF, a, 0, 0, 0),
            None => orig(),
        },
        Instr::LoadNull { dst } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_LOAD_NULL, a, 0, 0, 0),
            None => orig(),
        },
        Instr::LoadTrue { dst } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_LOAD_TRUE, a, 0, 0, 0),
            None => orig(),
        },
        Instr::LoadFalse { dst } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_LOAD_FALSE, a, 0, 0, 0),
            None => orig(),
        },
        Instr::LoadThis { dst } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_LOAD_THIS, a, 0, 0, 0),
            None => orig(),
        },
        Instr::CoerceThis => PackedInstr::new(OP_COERCE_THIS, 0, 0, 0, 0),
        Instr::LoadEmpty { dst } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_LOAD_EMPTY, a, 0, 0, 0),
            None => orig(),
        },
        Instr::CheckTdz { src, .. } => match fit_reg(src, num_regs) {
            Some(a) => PackedInstr::new(OP_CHECK_TDZ, a, 0, 0, 0),
            None => orig(),
        },
        Instr::ToElemKey { obj, key } => match (fit_reg(obj, num_regs), fit_reg(key, num_regs)) {
            (Some(a), Some(b)) => PackedInstr::new(OP_TO_ELEM_KEY, a, b, 0, 0),
            _ => orig(),
        },
        Instr::Move { dst, src } => match (fit_reg(dst, num_regs), fit_reg(src, num_regs)) {
            (Some(a), Some(b)) => PackedInstr::new(OP_MOVE, a, b, 0, 0),
            _ => orig(),
        },
        Instr::GetGlobal { dst, name } | Instr::GetGlobalOrUndef { dst, name } => {
            match fit_reg(dst, num_regs) {
                Some(a) if (name as usize) < str_len => {
                    PackedInstr::new(OP_GET_GLOBAL, a, 0, 0, name)
                }
                _ => orig(),
            }
        }
        Instr::SetGlobal { name, src } => match fit_reg(src, num_regs) {
            Some(a) if (name as usize) < str_len => PackedInstr::new(OP_SET_GLOBAL, a, 0, 0, name),
            _ => orig(),
        },
        Instr::GetLocalCell { dst, slot } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_GET_LOCAL_CELL, a, 0, 0, slot as u32),
            None => orig(),
        },
        Instr::SetLocalCell { slot, src } => match fit_reg(src, num_regs) {
            Some(a) => PackedInstr::new(OP_SET_LOCAL_CELL, a, 0, 0, slot as u32),
            None => orig(),
        },
        Instr::GetUpval { dst, idx } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_GET_UPVAL, a, 0, 0, idx as u32),
            None => orig(),
        },
        Instr::SetUpval { idx, src } => match fit_reg(src, num_regs) {
            Some(a) => PackedInstr::new(OP_SET_UPVAL, a, 0, 0, idx as u32),
            None => orig(),
        },
        Instr::Add { dst, lhs, rhs } => lower_rrr(OP_ADD, dst, lhs, rhs, num_regs, pc),
        Instr::AddIntImm { dst, lhs, imm } => {
            match (fit_reg(dst, num_regs), fit_reg(lhs, num_regs)) {
                (Some(a), Some(b)) => {
                    PackedInstr::new(OP_ADD_INT_IMM, a, b, 0, (imm as i32) as u32)
                }
                _ => orig(),
            }
        }
        Instr::Sub { dst, lhs, rhs } => lower_rrr(OP_SUB, dst, lhs, rhs, num_regs, pc),
        Instr::SubIntImm { dst, lhs, imm } => {
            match (fit_reg(dst, num_regs), fit_reg(lhs, num_regs)) {
                (Some(a), Some(b)) => {
                    PackedInstr::new(OP_SUB_INT_IMM, a, b, 0, (imm as i32) as u32)
                }
                _ => orig(),
            }
        }
        Instr::Mul { dst, lhs, rhs } => lower_rrr(OP_MUL, dst, lhs, rhs, num_regs, pc),
        Instr::Div { dst, lhs, rhs } => lower_rrr(OP_DIV, dst, lhs, rhs, num_regs, pc),
        Instr::Rem { dst, lhs, rhs } => lower_rrr(OP_REM, dst, lhs, rhs, num_regs, pc),
        Instr::Neg { dst, src } => match (fit_reg(dst, num_regs), fit_reg(src, num_regs)) {
            (Some(a), Some(b)) => PackedInstr::new(OP_NEG, a, b, 0, 0),
            _ => orig(),
        },
        Instr::BitNot { dst, src } => match (fit_reg(dst, num_regs), fit_reg(src, num_regs)) {
            (Some(a), Some(b)) => PackedInstr::new(OP_BIT_NOT, a, b, 0, 0),
            _ => orig(),
        },
        Instr::BitAnd { dst, lhs, rhs } => lower_rrr(OP_BIT_AND, dst, lhs, rhs, num_regs, pc),
        Instr::BitOr { dst, lhs, rhs } => lower_rrr(OP_BIT_OR, dst, lhs, rhs, num_regs, pc),
        Instr::BitXor { dst, lhs, rhs } => lower_rrr(OP_BIT_XOR, dst, lhs, rhs, num_regs, pc),
        Instr::Shl { dst, lhs, rhs } => lower_rrr(OP_SHL, dst, lhs, rhs, num_regs, pc),
        Instr::Shr { dst, lhs, rhs } => lower_rrr(OP_SHR, dst, lhs, rhs, num_regs, pc),
        Instr::Ushr { dst, lhs, rhs } => lower_rrr(OP_USHR, dst, lhs, rhs, num_regs, pc),
        Instr::Inc { reg } => match fit_reg(reg, num_regs) {
            Some(a) => PackedInstr::new(OP_INC, a, 0, 0, 0),
            None => orig(),
        },
        Instr::Dec { reg } => match fit_reg(reg, num_regs) {
            Some(a) => PackedInstr::new(OP_DEC, a, 0, 0, 0),
            None => orig(),
        },
        Instr::Not { dst, src } => match (fit_reg(dst, num_regs), fit_reg(src, num_regs)) {
            (Some(a), Some(b)) => PackedInstr::new(OP_NOT, a, b, 0, 0),
            _ => orig(),
        },
        Instr::StrictEq { dst, lhs, rhs } => lower_rrr(OP_STRICT_EQ, dst, lhs, rhs, num_regs, pc),
        Instr::StrictNe { dst, lhs, rhs } => lower_rrr(OP_STRICT_NE, dst, lhs, rhs, num_regs, pc),
        Instr::Eq { dst, lhs, rhs } => lower_rrr(OP_EQ, dst, lhs, rhs, num_regs, pc),
        Instr::Ne { dst, lhs, rhs } => lower_rrr(OP_NE, dst, lhs, rhs, num_regs, pc),
        Instr::Lt { dst, lhs, rhs } => lower_rrr(OP_LT, dst, lhs, rhs, num_regs, pc),
        Instr::Le { dst, lhs, rhs } => lower_rrr(OP_LE, dst, lhs, rhs, num_regs, pc),
        Instr::Gt { dst, lhs, rhs } => lower_rrr(OP_GT, dst, lhs, rhs, num_regs, pc),
        Instr::Ge { dst, lhs, rhs } => lower_rrr(OP_GE, dst, lhs, rhs, num_regs, pc),
        Instr::Jump { target } => {
            if (target as usize) < code_len {
                let op = if (target as usize) <= pc {
                    OP_JUMP_BACK
                } else {
                    OP_JUMP_FWD
                };
                PackedInstr::new(op, 0, 0, 0, target)
            } else {
                orig()
            }
        }
        Instr::JumpIfFalse { cond, target } => lower_cond_jump(
            OP_JUMP_IF_FALSE_FWD,
            OP_JUMP_IF_FALSE_BACK,
            cond,
            target,
            pc,
            code_len,
            num_regs,
        ),
        Instr::JumpIfTrue { cond, target } => lower_cond_jump(
            OP_JUMP_IF_TRUE_FWD,
            OP_JUMP_IF_TRUE_BACK,
            cond,
            target,
            pc,
            code_len,
            num_regs,
        ),
        Instr::JumpIfNullish { val, target } => lower_cond_jump(
            OP_JUMP_IF_NULLISH_FWD,
            OP_JUMP_IF_NULLISH_BACK,
            val,
            target,
            pc,
            code_len,
            num_regs,
        ),
        Instr::JumpIfNotNullish { val, target } => lower_cond_jump(
            OP_JUMP_IF_NOT_NULLISH_FWD,
            OP_JUMP_IF_NOT_NULLISH_BACK,
            val,
            target,
            pc,
            code_len,
            num_regs,
        ),
        Instr::LtJumpFalse { lhs, rhs, target } => lower_cmp_jump(
            OP_LT_JUMP_FALSE_FWD,
            OP_LT_JUMP_FALSE_BACK,
            lhs,
            rhs,
            target,
            pc,
            code_len,
            num_regs,
        ),
        Instr::LeJumpFalse { lhs, rhs, target } => lower_cmp_jump(
            OP_LE_JUMP_FALSE_FWD,
            OP_LE_JUMP_FALSE_BACK,
            lhs,
            rhs,
            target,
            pc,
            code_len,
            num_regs,
        ),
        Instr::LtIntImmJumpFalse { lhs, imm, target } => {
            if (target as usize) < code_len
                && let Some(a) = fit_reg(lhs, num_regs)
            {
                let op = if (target as usize) <= pc {
                    OP_LT_INT_IMM_JUMP_FALSE_BACK
                } else {
                    OP_LT_INT_IMM_JUMP_FALSE_FWD
                };
                PackedInstr::with_bc_i16(op, a, imm, target)
            } else {
                orig()
            }
        }
        Instr::NewObject { dst, cap } => match fit_reg(dst, num_regs) {
            Some(a) => PackedInstr::new(OP_NEW_OBJECT, a, 0, 0, cap as u32),
            None => orig(),
        },
        Instr::NewArray { dst, start, count } => match fit_reg(dst, num_regs) {
            Some(a) if count == 0 => PackedInstr::new(OP_NEW_ARRAY, a, 0, 0, 0),
            Some(a)
                if let Some(b) = fit_reg(start, num_regs)
                    && (start as usize) + (count as usize) <= num_regs.min(256) =>
            {
                PackedInstr::new(OP_NEW_ARRAY, a, b, 0, count as u32)
            }
            _ => orig(),
        },
        Instr::ArrayPush { arr, val } => match (fit_reg(arr, num_regs), fit_reg(val, num_regs)) {
            (Some(a), Some(b)) => PackedInstr::new(OP_ARRAY_PUSH, a, b, 0, 0),
            _ => orig(),
        },
        Instr::GetProp { dst, obj, key, ic } => {
            match (fit_reg(dst, num_regs), fit_reg(obj, num_regs)) {
                (Some(a), Some(b)) if (ic as usize) < ic_count => {
                    let op = if str_ids.get(key as usize) == Some(&length_key) {
                        OP_GET_LENGTH
                    } else {
                        OP_GET_PROP
                    };
                    PackedInstr::new(op, a, b, 0, ic)
                }
                _ => orig(),
            }
        }
        Instr::SetProp {
            obj,
            key: _,
            val,
            ic,
        } => match (fit_reg(obj, num_regs), fit_reg(val, num_regs)) {
            (Some(a), Some(b)) if (ic as usize) < ic_count => {
                PackedInstr::new(OP_SET_PROP, a, b, 0, ic)
            }
            _ => orig(),
        },
        Instr::GetElem { dst, obj, key } => lower_rrr(OP_GET_ELEM, dst, obj, key, num_regs, pc),
        Instr::ForInHas {
            state,
            obj,
            key,
            idx,
        } => match (
            fit_reg(state, num_regs),
            fit_reg(obj, num_regs),
            fit_reg(key, num_regs),
        ) {
            (Some(a), Some(b), Some(c)) if (idx as usize) < num_regs => {
                PackedInstr::new(OP_FOR_IN_HAS, a, b, c, u32::from(idx))
            }
            _ => orig(),
        },
        Instr::SetElem { obj, key, val } => lower_rrr(OP_SET_ELEM, obj, key, val, num_regs, pc),
        Instr::CallKnown {
            dst,
            proto_id,
            args_start,
            argc,
        } => {
            if proto_id == cur_proto_id && cur_is_simple {
                let copy_n = (argc as usize).min(arity);
                if copy_n <= (cur_init_regs as usize)
                    && (cur_init_regs as usize) <= num_regs
                    && let (Some(a), Ok(c)) = (fit_reg(dst, num_regs), u8::try_from(copy_n))
                {
                    let zero_regs = (cur_init_regs as usize) - copy_n;
                    let d = (num_regs as u32) | ((zero_regs as u32) << 16);
                    if c == 0 {
                        return PackedInstr::new(OP_CALL_SELF, a, 0, 0, d);
                    }
                    if let Some(b) = fit_reg(args_start, num_regs)
                        && (args_start as usize) + (c as usize) <= num_regs.min(256)
                    {
                        return PackedInstr::new(OP_CALL_SELF, a, b, c, d);
                    }
                }
            }
            match (fit_reg(dst, num_regs), u8::try_from(argc)) {
                (Some(a), Ok(0)) if (proto_id as usize) < funcs_len => {
                    PackedInstr::new(OP_CALL_KNOWN, a, 0, 0, proto_id)
                }
                (Some(a), Ok(c))
                    if (proto_id as usize) < funcs_len
                        && let Some(b) = fit_reg(args_start, num_regs)
                        && (args_start as usize) + (argc as usize) <= num_regs =>
                {
                    PackedInstr::new(OP_CALL_KNOWN, a, b, c, proto_id)
                }
                _ => orig(),
            }
        }
        Instr::Call {
            dst,
            callee,
            args_start,
            argc,
        } => match (fit_reg(dst, num_regs), fit_reg(callee, num_regs)) {
            (Some(a), Some(b)) if argc == 0 => PackedInstr::new(OP_CALL, a, b, 0, 0),
            (Some(a), Some(b))
                if let Some(c) = fit_reg(args_start, num_regs)
                    && (args_start as usize) + (argc as usize) <= num_regs =>
            {
                PackedInstr::new(OP_CALL, a, b, c, argc as u32)
            }
            _ => orig(),
        },
        Instr::CallMethod {
            dst,
            obj,
            key,
            args_start,
            argc,
            ic: _,
        } => {
            if argc == 1
                && str_ids.get(key as usize) == Some(&push_key)
                && let (Some(a), Some(b), Some(c)) = (
                    fit_reg(dst, num_regs),
                    fit_reg(obj, num_regs),
                    fit_reg(args_start, num_regs),
                )
            {
                PackedInstr::new(OP_CALL_PUSH_1, a, b, c, 0)
            } else {
                PackedInstr::new(OP_CALL_METHOD, 0, 0, 0, pc as u32)
            }
        }
        Instr::Construct {
            dst,
            callee,
            args_start,
            argc,
        } => match (fit_reg(dst, num_regs), fit_reg(callee, num_regs)) {
            (Some(a), Some(b)) if argc == 0 => PackedInstr::new(OP_CONSTRUCT, a, b, 0, 0),
            (Some(a), Some(b))
                if let Some(c) = fit_reg(args_start, num_regs)
                    && (args_start as usize) + (argc as usize) <= num_regs =>
            {
                PackedInstr::new(OP_CONSTRUCT, a, b, c, argc as u32)
            }
            _ => orig(),
        },
        Instr::Return { val } => match fit_reg(val, num_regs) {
            Some(a) => PackedInstr::new(OP_RETURN, a, 0, 0, 0),
            None => orig(),
        },
        Instr::DefineOwnProp { obj, key, val } => {
            match (fit_reg(obj, num_regs), fit_reg(val, num_regs)) {
                (Some(a), Some(b)) if (key as usize) < str_len => {
                    PackedInstr::new(OP_DEFINE_OWN_PROP, a, b, 0, key)
                }
                _ => orig(),
            }
        }
        Instr::MakeClosure { .. }
        | Instr::CallWithThis { .. }
        | Instr::ToNumber { .. }
        | Instr::ToNumeric { .. }
        | Instr::ToString { .. } => PackedInstr::new(OP_SLOW, 0, 0, 0, pc as u32),
        _ => orig(),
    }
}

#[inline(always)]
fn lower_rrr(op: u8, r0: u16, r1: u16, r2: u16, num_regs: usize, pc: usize) -> PackedInstr {
    match (
        fit_reg(r0, num_regs),
        fit_reg(r1, num_regs),
        fit_reg(r2, num_regs),
    ) {
        (Some(a), Some(b), Some(c)) => PackedInstr::new(op, a, b, c, 0),
        _ => PackedInstr::orig(pc as u32),
    }
}

#[inline(always)]
fn lower_cond_jump(
    op_fwd: u8,
    op_back: u8,
    cond: u16,
    target: u32,
    pc: usize,
    code_len: usize,
    num_regs: usize,
) -> PackedInstr {
    if (target as usize) < code_len
        && let Some(a) = fit_reg(cond, num_regs)
    {
        let op = if (target as usize) <= pc {
            op_back
        } else {
            op_fwd
        };
        PackedInstr::new(op, a, 0, 0, target)
    } else {
        PackedInstr::orig(pc as u32)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn lower_cmp_jump(
    op_fwd: u8,
    op_back: u8,
    lhs: u16,
    rhs: u16,
    target: u32,
    pc: usize,
    code_len: usize,
    num_regs: usize,
) -> PackedInstr {
    if (target as usize) < code_len
        && let (Some(a), Some(b)) = (fit_reg(lhs, num_regs), fit_reg(rhs, num_regs))
    {
        let op = if (target as usize) <= pc {
            op_back
        } else {
            op_fwd
        };
        PackedInstr::new(op, a, b, 0, target)
    } else {
        PackedInstr::orig(pc as u32)
    }
}

fn mark_targets(func: &FunctionProto, is_target: &mut [bool]) {
    for instr in &func.code {
        if let Some(t) = jump_target(*instr)
            && (t as usize) < is_target.len()
        {
            is_target[t as usize] = true;
        }
    }
    for h in &func.handlers {
        for pc in [h.try_start, h.try_end, h.catch_pc] {
            if (pc as usize) < is_target.len() {
                is_target[pc as usize] = true;
            }
        }
    }
    for rh in &func.return_handlers {
        for pc in [rh.try_start, rh.try_end, rh.handler_pc] {
            if (pc as usize) < is_target.len() {
                is_target[pc as usize] = true;
            }
        }
    }
}

#[inline(always)]
fn jump_target(instr: Instr) -> Option<u32> {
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

/// Reusable generation-stamped scratch buffer for conservative dead-register
/// queries during compare-branch fusion.
struct DeadRegQuery {
    visited_gen: Vec<u32>,
    gen_id: u32,
    stack: SmallVec<[usize; 32]>,
}

const MAX_DEAD_REG_STEPS: usize = 512;

impl DeadRegQuery {
    #[inline]
    fn new() -> Self {
        Self {
            visited_gen: Vec::new(),
            gen_id: 0,
            stack: SmallVec::new(),
        }
    }

    #[inline]
    fn is_reg_dead_at(&mut self, func: &FunctionProto, reg: u16, start: usize) -> bool {
        self.is_reg_dead_from(func, reg, start, func.code.len())
    }

    /// Conservatively verifies that `reg` is never read along any control-flow path
    /// (including exception and generator return handlers) reachable from `start1`
    /// or `start2` before being definitely overwritten.
    fn is_reg_dead_from(
        &mut self,
        func: &FunctionProto,
        reg: u16,
        start1: usize,
        start2: usize,
    ) -> bool {
        let code = &func.code;
        let len = code.len();
        if self.visited_gen.len() < len {
            self.visited_gen.resize(len, 0);
        }
        if self.gen_id == u32::MAX {
            self.visited_gen.fill(0);
            self.gen_id = 1;
        } else {
            self.gen_id += 1;
        }
        let gen_id = self.gen_id;

        self.stack.clear();
        self.stack.push(start1);
        self.stack.push(start2);

        let mut steps = 0usize;
        while let Some(p) = self.stack.pop() {
            if p >= len || self.visited_gen[p] == gen_id {
                continue;
            }
            steps += 1;
            if steps > MAX_DEAD_REG_STEPS {
                return false;
            }
            self.visited_gen[p] = gen_id;

            let p_u32 = p as u32;
            for h in &func.handlers {
                if p_u32 >= h.try_start && p_u32 < h.try_end && h.catch_reg != reg {
                    self.stack.push(h.catch_pc as usize);
                }
            }
            for rh in &func.return_handlers {
                if p_u32 >= rh.try_start && p_u32 < rh.try_end && rh.ret_reg != reg {
                    self.stack.push(rh.handler_pc as usize);
                }
            }

            let instr = code[p];
            if instr_reads_reg(instr, reg) {
                return false;
            }
            if instr_kills_reg(instr, reg) {
                continue;
            }

            match instr {
                Instr::Return { .. } | Instr::Throw { .. } => {}
                Instr::Jump { target } => {
                    self.stack.push(target as usize);
                }
                Instr::JumpIfFalse { target, .. }
                | Instr::JumpIfTrue { target, .. }
                | Instr::JumpIfNullish { target, .. }
                | Instr::JumpIfNotNullish { target, .. }
                | Instr::LtJumpFalse { target, .. }
                | Instr::LeJumpFalse { target, .. }
                | Instr::LtIntImmJumpFalse { target, .. } => {
                    self.stack.push(p + 1);
                    self.stack.push(target as usize);
                }
                _ => {
                    self.stack.push(p + 1);
                }
            }
        }

        true
    }
}

#[inline(always)]
fn reg_in_range(reg: u16, start: u16, count: u16) -> bool {
    count > 0 && reg >= start && (reg - start) < count
}

/// Exhaustive check for whether `instr` may read register `reg`.
fn instr_reads_reg(instr: Instr, reg: u16) -> bool {
    match instr {
        Instr::LoadConst { .. }
        | Instr::LoadInt { .. }
        | Instr::LoadUndef { .. }
        | Instr::LoadNull { .. }
        | Instr::LoadTrue { .. }
        | Instr::LoadFalse { .. }
        | Instr::LoadThis { .. }
        | Instr::GetGlobal { .. }
        | Instr::GetGlobalOrUndef { .. }
        | Instr::DeleteGlobal { .. }
        | Instr::DeclareGlobals { .. }
        | Instr::GetUpval { .. }
        | Instr::GetLocalCell { .. }
        | Instr::ReboxLocalCell { .. }
        | Instr::LoadEmpty { .. }
        | Instr::LoadNewTarget { .. }
        | Instr::LoadArguments { .. }
        | Instr::Jump { .. }
        | Instr::NewObject { .. }
        | Instr::GetTemplateObject { .. }
        | Instr::GetSuperProp { .. }
        | Instr::AllocPrivateBrand { .. }
        | Instr::CoerceThis
        | Instr::ThrowTypeError { .. }
        | Instr::ThrowReferenceError { .. }
        | Instr::GetSuperBase { .. }
        | Instr::MakeClosure { .. }
        | Instr::NewRegExp { .. }
        | Instr::ImportModule { .. }
        | Instr::LoadImportMeta { .. }
        | Instr::Nop => false,

        Instr::Move { src, .. }
        | Instr::CheckTdz { src, .. }
        | Instr::SetGlobal { src, .. }
        | Instr::SetUpval { src, .. }
        | Instr::SetLocalCell { src, .. }
        | Instr::AddIntImm { lhs: src, .. }
        | Instr::SubIntImm { lhs: src, .. }
        | Instr::Neg { src, .. }
        | Instr::BitNot { src, .. }
        | Instr::Inc { reg: src }
        | Instr::Dec { reg: src }
        | Instr::ToNumber { src, .. }
        | Instr::ToNumeric { src, .. }
        | Instr::ToString { src, .. }
        | Instr::Not { src, .. }
        | Instr::TypeOf { src, .. }
        | Instr::JumpIfFalse { cond: src, .. }
        | Instr::JumpIfTrue { cond: src, .. }
        | Instr::JumpIfNullish { val: src, .. }
        | Instr::JumpIfNotNullish { val: src, .. }
        | Instr::LtIntImmJumpFalse { lhs: src, .. }
        | Instr::GetProp { obj: src, .. }
        | Instr::ToPropKey { src, .. }
        | Instr::ObjectKeys { obj: src, .. }
        | Instr::FreezeObject { obj: src }
        | Instr::GetSuperElem { key: src, .. }
        | Instr::EnterWith { obj: src }
        | Instr::GetWithBinding { obj: src, .. }
        | Instr::Dispose { reg: src, .. }
        | Instr::Return { val: src }
        | Instr::Throw { val: src }
        | Instr::GetIterator { src, .. }
        | Instr::IterStep { iter: src, .. }
        | Instr::IterClose { iter: src }
        | Instr::Yield { val: src, .. }
        | Instr::Await { val: src, .. }
        | Instr::ExportBinding { val: src, .. }
        | Instr::ReexportBinding { ns: src, .. }
        | Instr::ExportStar { ns: src } => reg == src,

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
        | Instr::StrictEq { lhs, rhs, .. }
        | Instr::StrictNe { lhs, rhs, .. }
        | Instr::Eq { lhs, rhs, .. }
        | Instr::Ne { lhs, rhs, .. }
        | Instr::Lt { lhs, rhs, .. }
        | Instr::Le { lhs, rhs, .. }
        | Instr::Gt { lhs, rhs, .. }
        | Instr::Ge { lhs, rhs, .. }
        | Instr::In { lhs, rhs, .. }
        | Instr::InstanceOf { lhs, rhs, .. }
        | Instr::LtJumpFalse { lhs, rhs, .. }
        | Instr::LeJumpFalse { lhs, rhs, .. }
        | Instr::ArrayPush { arr: lhs, val: rhs }
        | Instr::ArraySpread { arr: lhs, src: rhs }
        | Instr::ObjectSpread { obj: lhs, src: rhs }
        | Instr::SetProp {
            obj: lhs, val: rhs, ..
        }
        | Instr::GetElem {
            obj: lhs, key: rhs, ..
        }
        | Instr::GetSuperRef {
            base: lhs,
            key: rhs,
            ..
        }
        | Instr::DefineOwnProp {
            obj: lhs, val: rhs, ..
        }
        | Instr::SetWithBinding {
            obj: lhs, src: rhs, ..
        }
        | Instr::DeleteElem {
            obj: lhs, key: rhs, ..
        }
        | Instr::ToElemKey { obj: lhs, key: rhs }
        | Instr::SetProto {
            obj: lhs,
            proto: rhs,
        }
        | Instr::SetHomeObject {
            func: lhs,
            home: rhs,
        }
        | Instr::SetSuperCtor {
            func: lhs,
            super_ctor: rhs,
        }
        | Instr::SetFieldInit {
            func: lhs,
            init_fn: rhs,
        }
        | Instr::GetPrivate {
            obj: lhs,
            brand: rhs,
            ..
        }
        | Instr::HasPrivate {
            obj: lhs,
            brand: rhs,
            ..
        }
        | Instr::MakeSuppressedError {
            error: lhs,
            suppressed: rhs,
            ..
        }
        | Instr::ObjectRest {
            src: lhs,
            excluded: rhs,
            ..
        }
        | Instr::SetFunctionName {
            func: lhs,
            key: rhs,
            ..
        } => reg == lhs || reg == rhs,

        Instr::ForInHas {
            state,
            obj,
            key,
            idx,
        } => reg == state || reg == obj || reg == key || reg == idx,

        Instr::SetElem { obj, key, val }
        | Instr::SetSuperRef {
            base: obj,
            key,
            val,
            ..
        }
        | Instr::DefineDataProp { obj, key, val }
        | Instr::DefineAccessor {
            obj,
            key,
            func: val,
            ..
        }
        | Instr::DefineMethod {
            obj,
            key,
            func: val,
            ..
        }
        | Instr::DefinePrivate {
            obj,
            brand: key,
            val,
            ..
        }
        | Instr::SetPrivate {
            obj,
            brand: key,
            val,
            ..
        }
        | Instr::CallSpread {
            callee: obj,
            this_reg: key,
            args_arr: val,
            ..
        } => reg == obj || reg == key || reg == val,
        Instr::ConstructSpread {
            callee, args_arr, ..
        } => reg == callee || reg == args_arr,

        Instr::DynamicImport { spec, opts, .. }
        | Instr::DynamicImportSource { spec, opts, .. }
        | Instr::DynamicImportDefer { spec, opts, .. } => {
            reg == spec || (opts != u16::MAX && reg == opts)
        }
        Instr::ResolveWith { objs, count, .. } => reg_in_range(reg, objs, count),
        Instr::NewArray { start, count, .. } => reg_in_range(reg, start, count),
        Instr::CallKnown {
            args_start, argc, ..
        } => reg_in_range(reg, args_start, argc),
        Instr::Call {
            callee,
            args_start,
            argc,
            ..
        }
        | Instr::DirectEval {
            callee,
            args_start,
            argc,
            ..
        }
        | Instr::Construct {
            callee,
            args_start,
            argc,
            ..
        } => reg == callee || reg_in_range(reg, args_start, argc),
        Instr::CallMethod {
            obj,
            args_start,
            argc,
            ..
        } => reg == obj || reg_in_range(reg, args_start, argc),
        Instr::CallWithThis {
            callee,
            this_reg,
            args_start,
            argc,
            ..
        } => reg == callee || reg == this_reg || reg_in_range(reg, args_start, argc),
        Instr::SuperCall {
            args_start, argc, ..
        } => {
            if argc == u16::MAX {
                reg == args_start
            } else {
                reg_in_range(reg, args_start, argc)
            }
        }
        Instr::SuperCallFrom {
            func,
            args_start,
            argc,
            ..
        } => {
            reg == func
                || reg == func.wrapping_add(1)
                || if argc == u16::MAX {
                    reg == args_start
                } else {
                    reg_in_range(reg, args_start, argc)
                }
        }
    }
}

/// Returns `true` if `instr` unconditionally overwrites `reg` on normal
/// completion (called only after confirming `!instr_reads_reg(instr, reg)`).
fn instr_kills_reg(instr: Instr, reg: u16) -> bool {
    match instr {
        Instr::LoadConst { dst, .. }
        | Instr::LoadInt { dst, .. }
        | Instr::LoadUndef { dst }
        | Instr::LoadEmpty { dst }
        | Instr::LoadNull { dst }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst }
        | Instr::LoadThis { dst }
        | Instr::Move { dst, .. }
        | Instr::GetGlobal { dst, .. }
        | Instr::GetGlobalOrUndef { dst, .. }
        | Instr::DeleteGlobal { dst, .. }
        | Instr::GetUpval { dst, .. }
        | Instr::GetLocalCell { dst, .. }
        | Instr::LoadNewTarget { dst }
        | Instr::LoadArguments { dst }
        | Instr::Add { dst, .. }
        | Instr::AddIntImm { dst, .. }
        | Instr::Sub { dst, .. }
        | Instr::SubIntImm { dst, .. }
        | Instr::Mul { dst, .. }
        | Instr::Div { dst, .. }
        | Instr::Rem { dst, .. }
        | Instr::Pow { dst, .. }
        | Instr::Neg { dst, .. }
        | Instr::BitNot { dst, .. }
        | Instr::BitAnd { dst, .. }
        | Instr::BitOr { dst, .. }
        | Instr::BitXor { dst, .. }
        | Instr::Shl { dst, .. }
        | Instr::Shr { dst, .. }
        | Instr::Ushr { dst, .. }
        | Instr::ToNumber { dst, .. }
        | Instr::ToNumeric { dst, .. }
        | Instr::ToString { dst, .. }
        | Instr::Not { dst, .. }
        | Instr::TypeOf { dst, .. }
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
        | Instr::NewObject { dst, .. }
        | Instr::NewArray { dst, .. }
        | Instr::GetProp { dst, .. }
        | Instr::GetElem { dst, .. }
        | Instr::ToPropKey { dst, .. }
        | Instr::DeleteElem { dst, .. }
        | Instr::ObjectKeys { dst, .. }
        | Instr::ForInHas { state: dst, .. }
        | Instr::GetTemplateObject { dst, .. }
        | Instr::SuperCall { dst, .. }
        | Instr::SuperCallFrom { dst, .. }
        | Instr::GetSuperProp { dst, .. }
        | Instr::GetSuperBase { dst }
        | Instr::GetSuperRef { dst, .. }
        | Instr::GetSuperElem { dst, .. }
        | Instr::AllocPrivateBrand { dst }
        | Instr::GetPrivate { dst, .. }
        | Instr::HasPrivate { dst, .. }
        | Instr::MakeSuppressedError { dst, .. }
        | Instr::ObjectRest { dst, .. }
        | Instr::MakeClosure { dst, .. }
        | Instr::Call { dst, .. }
        | Instr::DirectEval { dst, .. }
        | Instr::CallWithThis { dst, .. }
        | Instr::CallMethod { dst, .. }
        | Instr::CallKnown { dst, .. }
        | Instr::CallSpread { dst, .. }
        | Instr::Construct { dst, .. }
        | Instr::ConstructSpread { dst, .. }
        | Instr::GetIterator { dst, .. }
        | Instr::Yield { dst, .. }
        | Instr::Await { dst, .. }
        | Instr::NewRegExp { dst, .. }
        | Instr::ImportModule { dst, .. }
        | Instr::DynamicImport { dst, .. }
        | Instr::DynamicImportSource { dst, .. }
        | Instr::DynamicImportDefer { dst, .. }
        | Instr::LoadImportMeta { dst } => reg == dst,
        Instr::GetWithBinding { dst, .. } | Instr::ResolveWith { dst, .. } => reg == dst,
        Instr::IterStep {
            dst_val, dst_done, ..
        } => reg == dst_val || reg == dst_done,
        _ => false,
    }
}

/// Returns `true` if `func` requires zero-initializing local registers
/// `arity..num_regs` to `JsValue::UNDEFINED` on frame entry.
///
/// Returns `false` only when `is_simple`, there are no exception or return
/// handlers, `arity <= num_regs <= 128`, and a conservative forward
/// must-initialization dataflow pass proves that no reachable instruction can
/// read any register before it is definitely written along every incoming path
/// (with parameter registers `0..arity` initialized by the caller or
/// missing-argument zeroing).
pub(crate) fn compute_needs_reg_init(func: &FunctionProto, is_simple: bool) -> bool {
    let num_regs = func.num_regs as usize;
    let arity = func.arity as usize;
    let code = &func.code;
    let len = code.len();
    if !is_simple
        || !func.handlers.is_empty()
        || !func.return_handlers.is_empty()
        || len == 0
        || arity > num_regs
        || num_regs > 128
    {
        return true;
    }
    if arity == num_regs {
        return false;
    }

    let entry_mask: u128 = if arity == 0 {
        0
    } else if arity == 128 {
        !0u128
    } else {
        (1u128 << arity) - 1
    };

    let mut def_in: SmallVec<[u128; 64]> = smallvec::smallvec![0; len];
    let mut visited: SmallVec<[bool; 64]> = smallvec::smallvec![false; len];
    let mut stack: SmallVec<[usize; 32]> = SmallVec::new();
    visited[0] = true;
    def_in[0] = entry_mask;
    stack.push(0);

    let max_steps = len.saturating_mul(8).max(512);
    let mut steps = 0usize;

    while let Some(pc) = stack.pop() {
        steps += 1;
        if steps > max_steps {
            return true;
        }
        let in_mask = def_in[pc];
        let instr = code[pc];
        let Some(read_mask) = instr_read_mask(instr, num_regs) else {
            return true;
        };
        if (read_mask & !in_mask) != 0 {
            return true;
        }
        let Some(write_mask) = instr_write_mask(instr, num_regs) else {
            return true;
        };
        let out_mask = in_mask | write_mask;

        let mut push_succ = |succ: usize| -> bool {
            if succ >= len {
                return false;
            }
            if !visited[succ] {
                visited[succ] = true;
                def_in[succ] = out_mask;
                stack.push(succ);
            } else {
                let merged = def_in[succ] & out_mask;
                if merged != def_in[succ] {
                    def_in[succ] = merged;
                    stack.push(succ);
                }
            }
            true
        };

        match instr {
            Instr::Return { .. }
            | Instr::Throw { .. }
            | Instr::ThrowTypeError { .. }
            | Instr::ThrowReferenceError { .. } => {}
            Instr::Jump { target } => {
                if !push_succ(target as usize) {
                    return true;
                }
            }
            Instr::JumpIfFalse { target, .. }
            | Instr::JumpIfTrue { target, .. }
            | Instr::JumpIfNullish { target, .. }
            | Instr::JumpIfNotNullish { target, .. }
            | Instr::LtJumpFalse { target, .. }
            | Instr::LeJumpFalse { target, .. }
            | Instr::LtIntImmJumpFalse { target, .. } => {
                if !push_succ(pc + 1) || !push_succ(target as usize) {
                    return true;
                }
            }
            _ => {
                if !push_succ(pc + 1) {
                    return true;
                }
            }
        }
    }

    false
}

#[inline(always)]
fn reg_bit(reg: u16, num_regs: usize) -> Option<u128> {
    if (reg as usize) < num_regs {
        Some(1u128 << reg)
    } else {
        None
    }
}

#[inline(always)]
fn range_bits(start: u16, count: u16, num_regs: usize) -> Option<u128> {
    if count == 0 {
        return Some(0);
    }
    let end = (start as usize).checked_add(count as usize)?;
    if end > num_regs {
        return None;
    }
    let bits = if count >= 128 {
        !0u128
    } else {
        ((1u128 << count) - 1) << start
    };
    Some(bits)
}

/// Exhaustive bitmask of registers that `instr` may read (returns `None` if any
/// operand register is out of `0..num_regs`).
fn instr_read_mask(instr: Instr, num_regs: usize) -> Option<u128> {
    match instr {
        Instr::LoadConst { .. }
        | Instr::LoadInt { .. }
        | Instr::LoadUndef { .. }
        | Instr::LoadNull { .. }
        | Instr::LoadTrue { .. }
        | Instr::LoadFalse { .. }
        | Instr::LoadThis { .. }
        | Instr::GetGlobal { .. }
        | Instr::GetGlobalOrUndef { .. }
        | Instr::DeleteGlobal { .. }
        | Instr::DeclareGlobals { .. }
        | Instr::GetUpval { .. }
        | Instr::GetLocalCell { .. }
        | Instr::ReboxLocalCell { .. }
        | Instr::LoadEmpty { .. }
        | Instr::LoadNewTarget { .. }
        | Instr::LoadArguments { .. }
        | Instr::Jump { .. }
        | Instr::NewObject { .. }
        | Instr::GetTemplateObject { .. }
        | Instr::GetSuperProp { .. }
        | Instr::AllocPrivateBrand { .. }
        | Instr::CoerceThis
        | Instr::ThrowTypeError { .. }
        | Instr::ThrowReferenceError { .. }
        | Instr::GetSuperBase { .. }
        | Instr::MakeClosure { .. }
        | Instr::NewRegExp { .. }
        | Instr::ImportModule { .. }
        | Instr::LoadImportMeta { .. }
        | Instr::Nop => Some(0),

        Instr::Move { src, .. }
        | Instr::CheckTdz { src, .. }
        | Instr::SetGlobal { src, .. }
        | Instr::SetUpval { src, .. }
        | Instr::SetLocalCell { src, .. }
        | Instr::AddIntImm { lhs: src, .. }
        | Instr::SubIntImm { lhs: src, .. }
        | Instr::Neg { src, .. }
        | Instr::BitNot { src, .. }
        | Instr::Inc { reg: src }
        | Instr::Dec { reg: src }
        | Instr::ToNumber { src, .. }
        | Instr::ToNumeric { src, .. }
        | Instr::ToString { src, .. }
        | Instr::Not { src, .. }
        | Instr::TypeOf { src, .. }
        | Instr::JumpIfFalse { cond: src, .. }
        | Instr::JumpIfTrue { cond: src, .. }
        | Instr::JumpIfNullish { val: src, .. }
        | Instr::JumpIfNotNullish { val: src, .. }
        | Instr::LtIntImmJumpFalse { lhs: src, .. }
        | Instr::GetProp { obj: src, .. }
        | Instr::ToPropKey { src, .. }
        | Instr::ObjectKeys { obj: src, .. }
        | Instr::FreezeObject { obj: src }
        | Instr::GetSuperElem { key: src, .. }
        | Instr::EnterWith { obj: src }
        | Instr::GetWithBinding { obj: src, .. }
        | Instr::Dispose { reg: src, .. }
        | Instr::Return { val: src }
        | Instr::Throw { val: src }
        | Instr::GetIterator { src, .. }
        | Instr::IterStep { iter: src, .. }
        | Instr::IterClose { iter: src }
        | Instr::Yield { val: src, .. }
        | Instr::Await { val: src, .. }
        | Instr::ExportBinding { val: src, .. }
        | Instr::ReexportBinding { ns: src, .. }
        | Instr::ExportStar { ns: src } => reg_bit(src, num_regs),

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
        | Instr::StrictEq { lhs, rhs, .. }
        | Instr::StrictNe { lhs, rhs, .. }
        | Instr::Eq { lhs, rhs, .. }
        | Instr::Ne { lhs, rhs, .. }
        | Instr::Lt { lhs, rhs, .. }
        | Instr::Le { lhs, rhs, .. }
        | Instr::Gt { lhs, rhs, .. }
        | Instr::Ge { lhs, rhs, .. }
        | Instr::In { lhs, rhs, .. }
        | Instr::InstanceOf { lhs, rhs, .. }
        | Instr::LtJumpFalse { lhs, rhs, .. }
        | Instr::LeJumpFalse { lhs, rhs, .. }
        | Instr::ArrayPush { arr: lhs, val: rhs }
        | Instr::ArraySpread { arr: lhs, src: rhs }
        | Instr::ObjectSpread { obj: lhs, src: rhs }
        | Instr::SetProp {
            obj: lhs, val: rhs, ..
        }
        | Instr::GetElem {
            obj: lhs, key: rhs, ..
        }
        | Instr::GetSuperRef {
            base: lhs,
            key: rhs,
            ..
        }
        | Instr::DefineOwnProp {
            obj: lhs, val: rhs, ..
        }
        | Instr::SetWithBinding {
            obj: lhs, src: rhs, ..
        }
        | Instr::DeleteElem {
            obj: lhs, key: rhs, ..
        }
        | Instr::ToElemKey { obj: lhs, key: rhs }
        | Instr::SetProto {
            obj: lhs,
            proto: rhs,
        }
        | Instr::SetHomeObject {
            func: lhs,
            home: rhs,
        }
        | Instr::SetSuperCtor {
            func: lhs,
            super_ctor: rhs,
        }
        | Instr::SetFieldInit {
            func: lhs,
            init_fn: rhs,
        }
        | Instr::GetPrivate {
            obj: lhs,
            brand: rhs,
            ..
        }
        | Instr::HasPrivate {
            obj: lhs,
            brand: rhs,
            ..
        }
        | Instr::MakeSuppressedError {
            error: lhs,
            suppressed: rhs,
            ..
        }
        | Instr::ObjectRest {
            src: lhs,
            excluded: rhs,
            ..
        }
        | Instr::SetFunctionName {
            func: lhs,
            key: rhs,
            ..
        } => Some(reg_bit(lhs, num_regs)? | reg_bit(rhs, num_regs)?),

        Instr::ForInHas {
            state,
            obj,
            key,
            idx,
        } => Some(
            reg_bit(state, num_regs)?
                | reg_bit(obj, num_regs)?
                | reg_bit(key, num_regs)?
                | reg_bit(idx, num_regs)?,
        ),

        Instr::SetElem { obj, key, val }
        | Instr::SetSuperRef {
            base: obj,
            key,
            val,
            ..
        }
        | Instr::DefineDataProp { obj, key, val }
        | Instr::DefineAccessor {
            obj,
            key,
            func: val,
            ..
        }
        | Instr::DefineMethod {
            obj,
            key,
            func: val,
            ..
        }
        | Instr::DefinePrivate {
            obj,
            brand: key,
            val,
            ..
        }
        | Instr::SetPrivate {
            obj,
            brand: key,
            val,
            ..
        }
        | Instr::CallSpread {
            callee: obj,
            this_reg: key,
            args_arr: val,
            ..
        } => Some(reg_bit(obj, num_regs)? | reg_bit(key, num_regs)? | reg_bit(val, num_regs)?),
        Instr::ConstructSpread {
            callee, args_arr, ..
        } => Some(reg_bit(callee, num_regs)? | reg_bit(args_arr, num_regs)?),

        Instr::DynamicImport { spec, opts, .. }
        | Instr::DynamicImportSource { spec, opts, .. }
        | Instr::DynamicImportDefer { spec, opts, .. } => {
            let mut m = reg_bit(spec, num_regs)?;
            if opts != u16::MAX {
                m |= reg_bit(opts, num_regs)?;
            }
            Some(m)
        }
        Instr::ResolveWith { objs, count, .. } => range_bits(objs, count, num_regs),
        Instr::NewArray { start, count, .. } => range_bits(start, count, num_regs),
        Instr::CallKnown {
            args_start, argc, ..
        } => range_bits(args_start, argc, num_regs),
        Instr::Call {
            callee,
            args_start,
            argc,
            ..
        }
        | Instr::DirectEval {
            callee,
            args_start,
            argc,
            ..
        }
        | Instr::Construct {
            callee,
            args_start,
            argc,
            ..
        } => Some(reg_bit(callee, num_regs)? | range_bits(args_start, argc, num_regs)?),
        Instr::CallMethod {
            obj,
            args_start,
            argc,
            ..
        } => Some(reg_bit(obj, num_regs)? | range_bits(args_start, argc, num_regs)?),
        Instr::CallWithThis {
            callee,
            this_reg,
            args_start,
            argc,
            ..
        } => Some(
            reg_bit(callee, num_regs)?
                | reg_bit(this_reg, num_regs)?
                | range_bits(args_start, argc, num_regs)?,
        ),
        Instr::SuperCall {
            args_start, argc, ..
        } => {
            if argc == u16::MAX {
                reg_bit(args_start, num_regs)
            } else {
                range_bits(args_start, argc, num_regs)
            }
        }
        Instr::SuperCallFrom {
            func,
            args_start,
            argc,
            ..
        } => Some(
            reg_bit(func, num_regs)?
                | reg_bit(func.wrapping_add(1), num_regs)?
                | if argc == u16::MAX {
                    reg_bit(args_start, num_regs)?
                } else {
                    range_bits(args_start, argc, num_regs)?
                },
        ),
    }
}

/// Exhaustive bitmask of registers that `instr` unconditionally writes on
/// normal completion (returns `None` if any destination register is out of
/// `0..num_regs`).
fn instr_write_mask(instr: Instr, num_regs: usize) -> Option<u128> {
    match instr {
        Instr::LoadConst { dst, .. }
        | Instr::LoadInt { dst, .. }
        | Instr::LoadUndef { dst }
        | Instr::LoadEmpty { dst }
        | Instr::LoadNull { dst }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst }
        | Instr::LoadThis { dst }
        | Instr::Move { dst, .. }
        | Instr::GetGlobal { dst, .. }
        | Instr::GetGlobalOrUndef { dst, .. }
        | Instr::DeleteGlobal { dst, .. }
        | Instr::GetUpval { dst, .. }
        | Instr::GetLocalCell { dst, .. }
        | Instr::LoadNewTarget { dst }
        | Instr::LoadArguments { dst }
        | Instr::Add { dst, .. }
        | Instr::AddIntImm { dst, .. }
        | Instr::Sub { dst, .. }
        | Instr::SubIntImm { dst, .. }
        | Instr::Mul { dst, .. }
        | Instr::Div { dst, .. }
        | Instr::Rem { dst, .. }
        | Instr::Pow { dst, .. }
        | Instr::Neg { dst, .. }
        | Instr::BitNot { dst, .. }
        | Instr::BitAnd { dst, .. }
        | Instr::BitOr { dst, .. }
        | Instr::BitXor { dst, .. }
        | Instr::Shl { dst, .. }
        | Instr::Shr { dst, .. }
        | Instr::Ushr { dst, .. }
        | Instr::ToNumber { dst, .. }
        | Instr::ToNumeric { dst, .. }
        | Instr::ToString { dst, .. }
        | Instr::Not { dst, .. }
        | Instr::TypeOf { dst, .. }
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
        | Instr::NewObject { dst, .. }
        | Instr::NewArray { dst, .. }
        | Instr::GetProp { dst, .. }
        | Instr::GetElem { dst, .. }
        | Instr::ToPropKey { dst, .. }
        | Instr::DeleteElem { dst, .. }
        | Instr::ObjectKeys { dst, .. }
        | Instr::ForInHas { state: dst, .. }
        | Instr::GetTemplateObject { dst, .. }
        | Instr::SuperCall { dst, .. }
        | Instr::SuperCallFrom { dst, .. }
        | Instr::GetSuperProp { dst, .. }
        | Instr::GetSuperBase { dst }
        | Instr::GetSuperRef { dst, .. }
        | Instr::GetSuperElem { dst, .. }
        | Instr::AllocPrivateBrand { dst }
        | Instr::GetPrivate { dst, .. }
        | Instr::HasPrivate { dst, .. }
        | Instr::MakeSuppressedError { dst, .. }
        | Instr::ObjectRest { dst, .. }
        | Instr::MakeClosure { dst, .. }
        | Instr::Call { dst, .. }
        | Instr::DirectEval { dst, .. }
        | Instr::CallWithThis { dst, .. }
        | Instr::CallMethod { dst, .. }
        | Instr::CallKnown { dst, .. }
        | Instr::CallSpread { dst, .. }
        | Instr::Construct { dst, .. }
        | Instr::ConstructSpread { dst, .. }
        | Instr::GetIterator { dst, .. }
        | Instr::Yield { dst, .. }
        | Instr::Await { dst, .. }
        | Instr::NewRegExp { dst, .. }
        | Instr::ImportModule { dst, .. }
        | Instr::DynamicImport { dst, .. }
        | Instr::DynamicImportSource { dst, .. }
        | Instr::DynamicImportDefer { dst, .. }
        | Instr::LoadImportMeta { dst } => reg_bit(dst, num_regs),

        Instr::Inc { reg } | Instr::Dec { reg } => reg_bit(reg, num_regs),
        Instr::GetWithBinding { dst, .. } | Instr::ResolveWith { dst, .. } => {
            reg_bit(dst, num_regs)
        }
        Instr::IterStep {
            dst_val, dst_done, ..
        } => Some(reg_bit(dst_val, num_regs)? | reg_bit(dst_done, num_regs)?),

        Instr::SetGlobal { .. }
        | Instr::SetUpval { .. }
        | Instr::SetLocalCell { .. }
        | Instr::ReboxLocalCell { .. }
        | Instr::CheckTdz { .. }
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
        | Instr::ToElemKey { .. }
        | Instr::DefineOwnProp { .. }
        | Instr::DefineDataProp { .. }
        | Instr::SetProto { .. }
        | Instr::DefineAccessor { .. }
        | Instr::FreezeObject { .. }
        | Instr::SetHomeObject { .. }
        | Instr::SetSuperCtor { .. }
        | Instr::SetFieldInit { .. }
        | Instr::SetFunctionName { .. }
        | Instr::DefineMethod { .. }
        | Instr::DefinePrivate { .. }
        | Instr::SetPrivate { .. }
        | Instr::EnterWith { .. }
        | Instr::SetWithBinding { .. }
        | Instr::CoerceThis
        | Instr::Dispose { .. }
        | Instr::DeclareGlobals { .. }
        | Instr::ThrowTypeError { .. }
        | Instr::ThrowReferenceError { .. }
        | Instr::SetSuperRef { .. }
        | Instr::Return { .. }
        | Instr::Throw { .. }
        | Instr::IterClose { .. }
        | Instr::ExportBinding { .. }
        | Instr::ReexportBinding { .. }
        | Instr::ExportStar { .. }
        | Instr::Nop => Some(0),
    }
}
