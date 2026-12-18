//! Ahead-of-time IR optimization passes: peephole fusion and jump compaction.

use crate::ir::{CompiledModule, FunctionProto, Instr};

/// Runs all AOT optimization passes over every function in `module`.
pub fn optimize_module(module: &mut CompiledModule) {
    for func in &mut module.functions {
        optimize_function(func);
    }
}

fn optimize_function(func: &mut FunctionProto) {
    // Identify all branch and exception-handler target PCs so peephole fusion
    // never merges across a jump target boundary.
    let mut is_target = vec![false; func.code.len() + 1];
    for instr in &func.code {
        if let Some(t) = jump_target(instr)
            && (t as usize) < is_target.len()
        {
            is_target[t as usize] = true;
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

    // Pass 1: Peephole instruction fusion (replacing fused instructions with Nop
    // first so all offsets remain valid until compaction).
    let len = func.code.len();
    let mut i = 0;
    while i < len {
        // 3-instruction pattern:
        //   LoadInt { dst: t, imm }
        //   Lt { dst: c, lhs, rhs: t }
        //   JumpIfFalse { cond: c, target }
        // -> LtIntImmJumpFalse { lhs, imm, target }
        if i + 2 < len
            && !is_target[i + 1]
            && !is_target[i + 2]
            && let Instr::LoadInt { dst: tmp, imm } = func.code[i]
            && let Ok(imm16) = i16::try_from(imm)
            && let Instr::Lt {
                dst: cond,
                lhs,
                rhs,
            } = func.code[i + 1]
            && rhs == tmp
            && lhs != tmp
            && let Instr::JumpIfFalse {
                cond: jcond,
                target,
            } = func.code[i + 2]
            && jcond == cond
        {
            func.code[i] = Instr::LtIntImmJumpFalse {
                lhs,
                imm: imm16,
                target,
            };
            func.code[i + 1] = Instr::Nop;
            func.code[i + 2] = Instr::Nop;
            i += 3;
            continue;
        }

        // 2-instruction patterns
        if i + 1 < len && !is_target[i + 1] {
            match (func.code[i], func.code[i + 1]) {
                // LoadInt { dst: t, imm } + Add { dst, lhs, rhs: t } -> AddIntImm
                (Instr::LoadInt { dst: tmp, imm }, Instr::Add { dst, lhs, rhs })
                    if rhs == tmp && lhs != tmp && i16::try_from(imm).is_ok() =>
                {
                    func.code[i] = Instr::AddIntImm {
                        dst,
                        lhs,
                        imm: imm as i16,
                    };
                    func.code[i + 1] = Instr::Nop;
                    i += 2;
                    continue;
                }
                // LoadInt { dst: t, imm } + Sub { dst, lhs, rhs: t } -> SubIntImm
                (Instr::LoadInt { dst: tmp, imm }, Instr::Sub { dst, lhs, rhs })
                    if rhs == tmp && lhs != tmp && i16::try_from(imm).is_ok() =>
                {
                    func.code[i] = Instr::SubIntImm {
                        dst,
                        lhs,
                        imm: imm as i16,
                    };
                    func.code[i + 1] = Instr::Nop;
                    i += 2;
                    continue;
                }
                // Lt + JumpIfFalse -> LtJumpFalse
                (Instr::Lt { dst: c, lhs, rhs }, Instr::JumpIfFalse { cond, target })
                    if c == cond =>
                {
                    func.code[i] = Instr::LtJumpFalse { lhs, rhs, target };
                    func.code[i + 1] = Instr::Nop;
                    i += 2;
                    continue;
                }
                // Le + JumpIfFalse -> LeJumpFalse
                (Instr::Le { dst: c, lhs, rhs }, Instr::JumpIfFalse { cond, target })
                    if c == cond =>
                {
                    func.code[i] = Instr::LeJumpFalse { lhs, rhs, target };
                    func.code[i + 1] = Instr::Nop;
                    i += 2;
                    continue;
                }
                // Redundant self-move elimination
                (Instr::Move { dst, src }, _) if dst == src => {
                    func.code[i] = Instr::Nop;
                }
                _ => {}
            }
        } else if let Instr::Move { dst, src } = func.code[i]
            && dst == src
        {
            func.code[i] = Instr::Nop;
        }
        i += 1;
    }

    // Pass 1b: Eliminate unreachable dead instructions immediately following an
    // unconditional terminator (`Return`, `Jump`, `Throw`) until the next jump
    // or exception-handler target.
    let mut dead = false;
    for pc in 0..func.code.len() {
        if is_target[pc] {
            dead = false;
        }
        if dead {
            func.code[pc] = Instr::Nop;
        } else if matches!(
            func.code[pc],
            Instr::Return { .. } | Instr::Jump { .. } | Instr::Throw { .. }
        ) {
            dead = true;
        }
    }

    // Pass 2: Compact out all Nop instructions and remap branch/handler targets.
    let mut pc_map = vec![0u32; func.code.len() + 1];
    let mut compacted = Vec::with_capacity(func.code.len());
    for (old_pc, &instr) in func.code.iter().enumerate() {
        pc_map[old_pc] = compacted.len() as u32;
        if !matches!(instr, Instr::Nop) {
            compacted.push(instr);
        }
    }
    pc_map[func.code.len()] = compacted.len() as u32;

    for instr in &mut compacted {
        remap_jump_target(instr, &pc_map);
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
    func.code = compacted;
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
