//! Ahead-of-time IR optimization passes: peephole fusion and jump compaction.

use crate::ir::{CompiledModule, FunctionProto, Instr};

/// Maximum function bytecode length that uses stack scratch buffers instead of
/// heap-allocated scratch vectors.
const STACK_MAX_CODE_LEN: usize = 256;
const STACK_SCRATCH_LEN: usize = STACK_MAX_CODE_LEN + 1;

struct OptimizerScratch {
    is_target: Vec<bool>,
    pc_map: Vec<u32>,
}

/// Runs all AOT optimization passes over every function in `module`.
pub fn optimize_module(module: &mut CompiledModule) {
    let mut scratch = OptimizerScratch {
        is_target: Vec::new(),
        pc_map: Vec::new(),
    };
    for func in &mut module.functions {
        optimize_function(func, &mut scratch);
    }
}

fn optimize_function(func: &mut FunctionProto, scratch: &mut OptimizerScratch) {
    let len = func.code.len();
    if len == 0 {
        return;
    }

    let needed = len + 1;
    if needed <= STACK_SCRATCH_LEN {
        let mut is_target = [false; STACK_SCRATCH_LEN];
        let is_target = &mut is_target[..needed];
        let has_jumps = mark_targets(func, is_target);
        run_peephole_pass(&mut func.code, is_target);
        if has_jumps || !func.handlers.is_empty() || !func.return_handlers.is_empty() {
            let mut pc_map = [0u32; STACK_SCRATCH_LEN];
            compact_and_remap(func, is_target, &mut pc_map[..needed], has_jumps);
        } else {
            compact_without_targets(func);
        }
    } else {
        scratch.is_target.clear();
        scratch.is_target.resize(needed, false);
        let is_target = &mut scratch.is_target[..needed];
        let has_jumps = mark_targets(func, is_target);
        run_peephole_pass(&mut func.code, is_target);
        if has_jumps || !func.handlers.is_empty() || !func.return_handlers.is_empty() {
            scratch.pc_map.resize(needed, 0);
            compact_and_remap(func, is_target, &mut scratch.pc_map[..needed], has_jumps);
        } else {
            compact_without_targets(func);
        }
    }
}

fn mark_targets(func: &FunctionProto, is_target: &mut [bool]) -> bool {
    // Identify all branch and exception-handler target PCs so peephole fusion
    // never merges across a jump target boundary.
    let mut has_jumps = false;
    for instr in &func.code {
        if let Some(t) = jump_target(instr) {
            has_jumps = true;
            if (t as usize) < is_target.len() {
                is_target[t as usize] = true;
            }
        }
    }
    for h in &func.handlers {
        if (h.try_start as usize) < is_target.len() {
            is_target[h.try_start as usize] = true;
        }
        if (h.try_end as usize) < is_target.len() {
            is_target[h.try_end as usize] = true;
        }
        if (h.catch_pc as usize) < is_target.len() {
            is_target[h.catch_pc as usize] = true;
        }
    }
    for rh in &func.return_handlers {
        if (rh.try_start as usize) < is_target.len() {
            is_target[rh.try_start as usize] = true;
        }
        if (rh.try_end as usize) < is_target.len() {
            is_target[rh.try_end as usize] = true;
        }
        if (rh.handler_pc as usize) < is_target.len() {
            is_target[rh.handler_pc as usize] = true;
        }
    }
    has_jumps
}

fn run_peephole_pass(code: &mut [Instr], is_target: &[bool]) {
    // Pass 1: Peephole instruction fusion (replacing fused instructions with Nop
    // first so all offsets remain valid until compaction).
    // Keep a fused operation at its operator PC so it retains the operator location.
    // Dispatch on `code[i]` first so non-matching instructions never touch
    // `code[i + 1]` or `is_target[i + 1]`.
    let len = code.len();
    let mut i = 0;
    while i < len {
        match code[i] {
            Instr::LoadInt { dst: tmp, imm } => {
                if i + 1 < len
                    && !is_target[i + 1]
                    && let Ok(imm16) = i16::try_from(imm)
                {
                    match code[i + 1] {
                        // 3-instruction pattern:
                        //   LoadInt { dst: t, imm }
                        //   Lt { dst: c, lhs, rhs: t }
                        //   JumpIfFalse { cond: c, target }
                        // -> LtIntImmJumpFalse { lhs, imm, target }
                        Instr::Lt {
                            dst: cond,
                            lhs,
                            rhs,
                        } if rhs == tmp && lhs != tmp => {
                            if i + 2 < len
                                && !is_target[i + 2]
                                && let Instr::JumpIfFalse {
                                    cond: jcond,
                                    target,
                                } = code[i + 2]
                                && jcond == cond
                            {
                                code[i + 1] = Instr::LtIntImmJumpFalse {
                                    lhs,
                                    imm: imm16,
                                    target,
                                };
                                code[i] = Instr::Nop;
                                code[i + 2] = Instr::Nop;
                                i += 3;
                                continue;
                            }
                        }
                        // LoadInt { dst: t, imm } + Add { dst, lhs, rhs: t } -> AddIntImm
                        Instr::Add { dst, lhs, rhs } if rhs == tmp && lhs != tmp => {
                            code[i + 1] = Instr::AddIntImm {
                                dst,
                                lhs,
                                imm: imm16,
                            };
                            code[i] = Instr::Nop;
                            i += 2;
                            continue;
                        }
                        // LoadInt { dst: t, imm } + Sub { dst, lhs, rhs: t } -> SubIntImm
                        Instr::Sub { dst, lhs, rhs } if rhs == tmp && lhs != tmp => {
                            code[i + 1] = Instr::SubIntImm {
                                dst,
                                lhs,
                                imm: imm16,
                            };
                            code[i] = Instr::Nop;
                            i += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            // Lt + JumpIfFalse -> LtJumpFalse
            Instr::Lt { dst: c, lhs, rhs } => {
                if i + 1 < len
                    && !is_target[i + 1]
                    && let Instr::JumpIfFalse { cond, target } = code[i + 1]
                    && c == cond
                {
                    code[i] = Instr::LtJumpFalse { lhs, rhs, target };
                    code[i + 1] = Instr::Nop;
                    i += 2;
                    continue;
                }
            }
            // Le + JumpIfFalse -> LeJumpFalse
            Instr::Le { dst: c, lhs, rhs } => {
                if i + 1 < len
                    && !is_target[i + 1]
                    && let Instr::JumpIfFalse { cond, target } = code[i + 1]
                    && c == cond
                {
                    code[i] = Instr::LeJumpFalse { lhs, rhs, target };
                    code[i + 1] = Instr::Nop;
                    i += 2;
                    continue;
                }
            }
            // Redundant self-move elimination
            Instr::Move { dst, src } if dst == src => {
                code[i] = Instr::Nop;
            }
            _ => {}
        }
        i += 1;
    }
}

/// Fused dead-code elimination and in-place compaction for functions with no
/// jump targets or exception/return handlers.
fn compact_without_targets(func: &mut FunctionProto) {
    let code = &mut func.code;
    let old_len = code.len();
    let mut write_pc = 0usize;
    for old_pc in 0..old_len {
        let instr = code[old_pc];
        if matches!(instr, Instr::Nop) {
            continue;
        }
        if write_pc != old_pc {
            code[write_pc] = instr;
            if let Some(source) = &mut func.source {
                source.positions[write_pc] = source.positions[old_pc];
            }
        }
        write_pc += 1;
        if matches!(
            instr,
            Instr::Return { .. } | Instr::Jump { .. } | Instr::Throw { .. }
        ) {
            break;
        }
    }
    code.truncate(write_pc);
    if let Some(source) = &mut func.source {
        source.positions.truncate(write_pc);
    }
}

/// Fused dead-code elimination, in-place compaction, and target remapping.
fn compact_and_remap(
    func: &mut FunctionProto,
    is_target: &[bool],
    pc_map: &mut [u32],
    has_jumps: bool,
) {
    let old_len = func.code.len();
    let mut write_pc = 0usize;
    let mut dead = false;
    for old_pc in 0..old_len {
        pc_map[old_pc] = write_pc as u32;
        if is_target[old_pc] {
            dead = false;
        }
        if dead {
            continue;
        }
        let instr = func.code[old_pc];
        if matches!(instr, Instr::Nop) {
            continue;
        }
        if matches!(
            instr,
            Instr::Return { .. } | Instr::Jump { .. } | Instr::Throw { .. }
        ) {
            dead = true;
        }
        if write_pc != old_pc {
            func.code[write_pc] = instr;
            if let Some(source) = &mut func.source {
                source.positions[write_pc] = source.positions[old_pc];
            }
        }
        write_pc += 1;
    }
    pc_map[old_len] = write_pc as u32;

    if write_pc == old_len {
        // No instructions were removed; all PCs are unchanged.
        return;
    }

    func.code.truncate(write_pc);
    if let Some(source) = &mut func.source {
        source.positions.truncate(write_pc);
    }

    if has_jumps {
        for instr in &mut func.code {
            remap_jump_target(instr, pc_map);
        }
    }
    for h in &mut func.handlers {
        h.try_start = pc_map[h.try_start as usize];
        h.try_end = pc_map[h.try_end as usize];
        h.catch_pc = pc_map[h.catch_pc as usize];
    }
    for rh in &mut func.return_handlers {
        rh.try_start = pc_map[rh.try_start as usize];
        rh.try_end = pc_map[rh.try_end as usize];
        rh.handler_pc = pc_map[rh.handler_pc as usize];
    }
}

#[inline]
fn jump_target(instr: &Instr) -> Option<u32> {
    match *instr {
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
fn remap_jump_target(instr: &mut Instr, pc_map: &[u32]) {
    match instr {
        Instr::Jump { target }
        | Instr::JumpIfFalse { target, .. }
        | Instr::JumpIfTrue { target, .. }
        | Instr::JumpIfNullish { target, .. }
        | Instr::JumpIfNotNullish { target, .. }
        | Instr::LtJumpFalse { target, .. }
        | Instr::LeJumpFalse { target, .. }
        | Instr::LtIntImmJumpFalse { target, .. } => {
            *target = pc_map[*target as usize];
        }
        _ => {}
    }
}
