//! Ahead-of-time IR optimization passes: peephole fusion and jump compaction.

use std::mem::MaybeUninit;

use crate::ir::{CompiledModule, FunctionProto, Instr};

/// Number of 64-bit words in the stack-allocated jump-target bitset.
/// Covers functions up to 319 instructions (`len + 1 <= 320`).
const STACK_BITSET_WORDS: usize = 5;
/// Maximum `len + 1` PC slots that use stack scratch buffers instead of
/// heap-allocated scratch vectors.
const STACK_SCRATCH_LEN: usize = STACK_BITSET_WORDS * 64;
/// Maximum live jump instructions recorded on the stack for targeted target
/// remapping before falling back to a full instruction scan.
const STACK_JUMP_PCS_CAP: usize = 32;

struct OptimizerScratch {
    is_target: Vec<u64>,
    pc_map: Vec<u32>,
}

struct TargetBitset<'a> {
    words: &'a mut [u64],
    len: usize,
}

impl<'a> TargetBitset<'a> {
    #[inline]
    fn new(words: &'a mut [u64], len: usize) -> Self {
        assert!(words.len() >= len.div_ceil(64));
        Self { words, len }
    }

    #[inline]
    fn set(&mut self, pc: u32) {
        let idx = pc as usize;
        if idx < self.len {
            self.words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    fn get(&self, pc: usize) -> bool {
        debug_assert!(pc < self.len);
        (self.words[pc >> 6] & (1u64 << (pc & 63))) != 0
    }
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
        let mut is_target_words = [0u64; STACK_BITSET_WORDS];
        let mut targets = TargetBitset::new(&mut is_target_words, needed);
        let has_jumps = mark_targets(func, &mut targets);
        if has_jumps || !func.handlers.is_empty() || !func.return_handlers.is_empty() {
            let mut pc_map = [MaybeUninit::<u32>::uninit(); STACK_SCRATCH_LEN];
            peephole_compact_and_remap(func, &targets, &mut pc_map[..needed]);
        } else {
            peephole_and_compact_without_targets(&mut func.code);
        }
    } else {
        let word_count = needed.div_ceil(64);
        scratch.is_target.clear();
        scratch.is_target.resize(word_count, 0);
        let mut targets = TargetBitset::new(&mut scratch.is_target, needed);
        let has_jumps = mark_targets(func, &mut targets);
        if has_jumps || !func.handlers.is_empty() || !func.return_handlers.is_empty() {
            scratch.pc_map.clear();
            scratch.pc_map.reserve(needed);
            let pc_map = &mut scratch.pc_map.spare_capacity_mut()[..needed];
            peephole_compact_and_remap(func, &targets, pc_map);
        } else {
            peephole_and_compact_without_targets(&mut func.code);
        }
    }
}

fn mark_targets(func: &FunctionProto, targets: &mut TargetBitset<'_>) -> bool {
    // Identify all branch and exception-handler target PCs so peephole fusion
    // never merges across a jump target boundary.
    let mut has_jumps = false;
    for instr in &func.code {
        if let Some(t) = jump_target(instr) {
            has_jumps = true;
            targets.set(t);
        }
    }
    for h in &func.handlers {
        targets.set(h.try_start);
        targets.set(h.try_end);
        targets.set(h.catch_pc);
    }
    for rh in &func.return_handlers {
        targets.set(rh.try_start);
        targets.set(rh.try_end);
        targets.set(rh.handler_pc);
    }
    has_jumps
}

/// Fused peephole optimization, dead-code elimination, and in-place compaction
/// for functions with no jumps or exception/return handlers.
fn peephole_and_compact_without_targets(code: &mut Vec<Instr>) {
    let old_len = code.len();
    let slice = code.as_mut_slice();
    let mut write_pc = 0usize;
    let mut old_pc = 0usize;
    while old_pc < old_len {
        match slice[old_pc] {
            Instr::Nop => {
                old_pc += 1;
                continue;
            }
            Instr::Move { dst, src } if dst == src => {
                old_pc += 1;
                continue;
            }
            Instr::LoadInt { dst: tmp, imm } => {
                if old_pc + 1 < old_len
                    && let Ok(imm16) = i16::try_from(imm)
                {
                    match slice[old_pc + 1] {
                        // LoadInt { dst: t, imm } + Add { dst, lhs, rhs: t } -> AddIntImm
                        Instr::Add { dst, lhs, rhs } if rhs == tmp && lhs != tmp => {
                            slice[write_pc] = Instr::AddIntImm {
                                dst,
                                lhs,
                                imm: imm16,
                            };
                            write_pc += 1;
                            old_pc += 2;
                            continue;
                        }
                        // LoadInt { dst: t, imm } + Sub { dst, lhs, rhs: t } -> SubIntImm
                        Instr::Sub { dst, lhs, rhs } if rhs == tmp && lhs != tmp => {
                            slice[write_pc] = Instr::SubIntImm {
                                dst,
                                lhs,
                                imm: imm16,
                            };
                            write_pc += 1;
                            old_pc += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            Instr::Return { .. } | Instr::Throw { .. } => {
                if write_pc != old_pc {
                    slice[write_pc] = slice[old_pc];
                }
                write_pc += 1;
                break;
            }
            _ => {}
        }

        if write_pc != old_pc {
            slice[write_pc] = slice[old_pc];
        }
        write_pc += 1;
        old_pc += 1;
    }
    code.truncate(write_pc);
}

#[inline(always)]
fn record_jump(
    jump_pcs: &mut [MaybeUninit<u32>; STACK_JUMP_PCS_CAP],
    jump_count: &mut usize,
    pc: usize,
) {
    if *jump_count < STACK_JUMP_PCS_CAP {
        jump_pcs[*jump_count].write(pc as u32);
    }
    *jump_count += 1;
}

/// Fused peephole optimization, dead-code elimination, in-place compaction,
/// and target remapping.
fn peephole_compact_and_remap(
    func: &mut FunctionProto,
    targets: &TargetBitset<'_>,
    pc_map: &mut [MaybeUninit<u32>],
) {
    let old_len = func.code.len();
    let needed = old_len + 1;
    assert_eq!(pc_map.len(), needed);
    assert!(targets.words.len() > (old_len >> 6));

    let code = func.code.as_mut_slice();
    let mut write_pc = 0usize;
    let mut dead = false;
    let mut jump_pcs = [MaybeUninit::<u32>::uninit(); STACK_JUMP_PCS_CAP];
    let mut jump_count = 0usize;

    let mut old_pc = 0usize;
    while old_pc < old_len {
        pc_map[old_pc].write(write_pc as u32);
        if dead {
            if !targets.get(old_pc) {
                old_pc += 1;
                continue;
            }
            dead = false;
        }

        match code[old_pc] {
            Instr::Nop => {
                old_pc += 1;
                continue;
            }
            // Redundant self-move elimination
            Instr::Move { dst, src } if dst == src => {
                old_pc += 1;
                continue;
            }
            Instr::LoadInt { dst: tmp, imm } => {
                if old_pc + 1 < old_len
                    && !targets.get(old_pc + 1)
                    && let Ok(imm16) = i16::try_from(imm)
                {
                    match code[old_pc + 1] {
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
                            if old_pc + 2 < old_len
                                && !targets.get(old_pc + 2)
                                && let Instr::JumpIfFalse {
                                    cond: jcond,
                                    target,
                                } = code[old_pc + 2]
                                && jcond == cond
                            {
                                code[write_pc] = Instr::LtIntImmJumpFalse {
                                    lhs,
                                    imm: imm16,
                                    target,
                                };
                                record_jump(&mut jump_pcs, &mut jump_count, write_pc);
                                write_pc += 1;
                                pc_map[old_pc + 1].write(write_pc as u32);
                                pc_map[old_pc + 2].write(write_pc as u32);
                                old_pc += 3;
                                continue;
                            }
                        }
                        // LoadInt { dst: t, imm } + Add { dst, lhs, rhs: t } -> AddIntImm
                        Instr::Add { dst, lhs, rhs } if rhs == tmp && lhs != tmp => {
                            code[write_pc] = Instr::AddIntImm {
                                dst,
                                lhs,
                                imm: imm16,
                            };
                            write_pc += 1;
                            pc_map[old_pc + 1].write(write_pc as u32);
                            old_pc += 2;
                            continue;
                        }
                        // LoadInt { dst: t, imm } + Sub { dst, lhs, rhs: t } -> SubIntImm
                        Instr::Sub { dst, lhs, rhs } if rhs == tmp && lhs != tmp => {
                            code[write_pc] = Instr::SubIntImm {
                                dst,
                                lhs,
                                imm: imm16,
                            };
                            write_pc += 1;
                            pc_map[old_pc + 1].write(write_pc as u32);
                            old_pc += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            // Lt + JumpIfFalse -> LtJumpFalse
            Instr::Lt { dst: c, lhs, rhs } => {
                if old_pc + 1 < old_len
                    && !targets.get(old_pc + 1)
                    && let Instr::JumpIfFalse { cond, target } = code[old_pc + 1]
                    && c == cond
                {
                    code[write_pc] = Instr::LtJumpFalse { lhs, rhs, target };
                    record_jump(&mut jump_pcs, &mut jump_count, write_pc);
                    write_pc += 1;
                    pc_map[old_pc + 1].write(write_pc as u32);
                    old_pc += 2;
                    continue;
                }
            }
            // Le + JumpIfFalse -> LeJumpFalse
            Instr::Le { dst: c, lhs, rhs } => {
                if old_pc + 1 < old_len
                    && !targets.get(old_pc + 1)
                    && let Instr::JumpIfFalse { cond, target } = code[old_pc + 1]
                    && c == cond
                {
                    code[write_pc] = Instr::LeJumpFalse { lhs, rhs, target };
                    record_jump(&mut jump_pcs, &mut jump_count, write_pc);
                    write_pc += 1;
                    pc_map[old_pc + 1].write(write_pc as u32);
                    old_pc += 2;
                    continue;
                }
            }
            Instr::Jump { .. } => {
                dead = true;
                record_jump(&mut jump_pcs, &mut jump_count, write_pc);
            }
            Instr::Return { .. } | Instr::Throw { .. } => {
                dead = true;
            }
            Instr::JumpIfFalse { .. }
            | Instr::JumpIfTrue { .. }
            | Instr::JumpIfNullish { .. }
            | Instr::JumpIfNotNullish { .. }
            | Instr::LtJumpFalse { .. }
            | Instr::LeJumpFalse { .. }
            | Instr::LtIntImmJumpFalse { .. } => {
                record_jump(&mut jump_pcs, &mut jump_count, write_pc);
            }
            _ => {}
        }

        if write_pc != old_pc {
            code[write_pc] = code[old_pc];
        }
        write_pc += 1;
        old_pc += 1;
    }
    pc_map[old_len].write(write_pc as u32);

    if write_pc == old_len {
        // No instructions were removed; all PCs are unchanged.
        return;
    }

    func.code.truncate(write_pc);

    // SAFETY: every index in `0..=old_len` (`0..needed`) was initialized by the
    // forward pass above, including skipped fused slots and the `old_len` sentinel.
    let pc_map: &[u32] =
        unsafe { std::slice::from_raw_parts(pc_map.as_ptr().cast::<u32>(), needed) };

    if jump_count <= STACK_JUMP_PCS_CAP {
        for slot in &jump_pcs[..jump_count] {
            // SAFETY: slots `0..jump_count` were initialized when live jumps were emitted.
            let pc = unsafe { slot.assume_init() } as usize;
            remap_jump_target(&mut func.code[pc], pc_map);
        }
    } else {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExceptionHandler, ReturnHandler};

    fn make_proto(
        code: Vec<Instr>,
        handlers: Vec<ExceptionHandler>,
        return_handlers: Vec<ReturnHandler>,
    ) -> FunctionProto {
        FunctionProto {
            name_str: 0,
            arity: 0,
            length: 0,
            has_rest: false,
            is_arrow: false,
            is_generator: false,
            is_async: false,
            is_method: false,
            uses_arguments: false,
            mapped_arguments: false,
            strict: false,
            num_regs: 8,
            num_local_cells: 0,
            captured_params: Vec::new(),
            upvalues: Vec::new(),
            ic_count: 0,
            handlers,
            return_handlers,
            code,
        }
    }

    fn optimize_one(
        code: Vec<Instr>,
        handlers: Vec<ExceptionHandler>,
        return_handlers: Vec<ReturnHandler>,
    ) -> FunctionProto {
        let mut module = CompiledModule {
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: vec![make_proto(code, handlers, return_handlers)],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        };
        optimize_module(&mut module);
        module.functions.pop().unwrap()
    }

    #[test]
    fn peephole_fusion_and_target_boundaries() {
        // 3-instr fusion LoadInt + Lt + JumpIfFalse -> LtIntImmJumpFalse with remapped target.
        let fused3 = optimize_one(
            vec![
                Instr::Move { dst: 0, src: 0 },
                Instr::LoadInt { dst: 1, imm: 5 },
                Instr::Lt {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::JumpIfFalse { cond: 2, target: 5 },
                Instr::Return { val: 0 },
                Instr::Return { val: 1 },
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            fused3.code,
            vec![
                Instr::LtIntImmJumpFalse {
                    lhs: 0,
                    imm: 5,
                    target: 2,
                },
                Instr::Return { val: 0 },
                Instr::Return { val: 1 },
            ]
        );

        // Target at +1 blocks LoadInt+Lt+JumpIfFalse, but Lt+JumpIfFalse still fuses.
        let blocked_at_1 = optimize_one(
            vec![
                Instr::JumpIfTrue { cond: 3, target: 2 },
                Instr::LoadInt { dst: 1, imm: 5 },
                Instr::Lt {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::JumpIfFalse { cond: 2, target: 5 },
                Instr::Return { val: 0 },
                Instr::Return { val: 1 },
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            blocked_at_1.code,
            vec![
                Instr::JumpIfTrue { cond: 3, target: 2 },
                Instr::LoadInt { dst: 1, imm: 5 },
                Instr::LtJumpFalse {
                    lhs: 0,
                    rhs: 1,
                    target: 4,
                },
                Instr::Return { val: 0 },
                Instr::Return { val: 1 },
            ]
        );

        // Target at +2 blocks both LoadInt+Lt+JumpIfFalse and Lt+JumpIfFalse.
        let blocked_at_2 = optimize_one(
            vec![
                Instr::Move { dst: 0, src: 0 },
                Instr::JumpIfTrue { cond: 3, target: 4 },
                Instr::LoadInt { dst: 1, imm: 5 },
                Instr::Lt {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::JumpIfFalse { cond: 2, target: 6 },
                Instr::Return { val: 0 },
                Instr::Return { val: 1 },
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            blocked_at_2.code,
            vec![
                Instr::JumpIfTrue { cond: 3, target: 3 },
                Instr::LoadInt { dst: 1, imm: 5 },
                Instr::Lt {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::JumpIfFalse { cond: 2, target: 5 },
                Instr::Return { val: 0 },
                Instr::Return { val: 1 },
            ]
        );

        // Out-of-i16 LoadInt and lhs == tmp fall back to 2-instr LtJumpFalse.
        let fallback_lt = optimize_one(
            vec![
                Instr::LoadInt {
                    dst: 1,
                    imm: 100_000,
                },
                Instr::Lt {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::JumpIfFalse { cond: 2, target: 6 },
                Instr::LoadInt { dst: 1, imm: 3 },
                Instr::Lt {
                    dst: 2,
                    lhs: 1,
                    rhs: 1,
                },
                Instr::JumpIfFalse { cond: 2, target: 6 },
                Instr::Return { val: 0 },
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            fallback_lt.code,
            vec![
                Instr::LoadInt {
                    dst: 1,
                    imm: 100_000,
                },
                Instr::LtJumpFalse {
                    lhs: 0,
                    rhs: 1,
                    target: 4,
                },
                Instr::LoadInt { dst: 1, imm: 3 },
                Instr::LtJumpFalse {
                    lhs: 1,
                    rhs: 1,
                    target: 4,
                },
                Instr::Return { val: 0 },
            ]
        );

        // Le + JumpIfFalse, LoadInt + Sub, self-move at jump target, dead code after Jump/Throw.
        let mixed = optimize_one(
            vec![
                Instr::Le {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::JumpIfFalse { cond: 2, target: 6 },
                Instr::LoadInt { dst: 3, imm: 4 },
                Instr::Sub {
                    dst: 0,
                    lhs: 0,
                    rhs: 3,
                },
                Instr::Jump { target: 7 },
                Instr::LoadInt { dst: 4, imm: 99 },
                Instr::Move { dst: 0, src: 0 },
                Instr::Return { val: 0 },
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            mixed.code,
            vec![
                Instr::LeJumpFalse {
                    lhs: 0,
                    rhs: 1,
                    target: 3,
                },
                Instr::SubIntImm {
                    dst: 0,
                    lhs: 0,
                    imm: 4,
                },
                Instr::Jump { target: 3 },
                Instr::Return { val: 0 },
            ]
        );

        // Trailing partial patterns at exact end of code must not read out of bounds.
        let end_load = optimize_one(
            vec![
                Instr::JumpIfNullish { val: 0, target: 2 },
                Instr::LoadInt { dst: 1, imm: 7 },
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            end_load.code,
            vec![
                Instr::JumpIfNullish { val: 0, target: 2 },
                Instr::LoadInt { dst: 1, imm: 7 },
            ]
        );

        let end_load_lt = optimize_one(
            vec![
                Instr::Move { dst: 0, src: 0 },
                Instr::LoadInt { dst: 1, imm: 7 },
                Instr::Lt {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            end_load_lt.code,
            vec![
                Instr::LoadInt { dst: 1, imm: 7 },
                Instr::Lt {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
            ]
        );

        // No-jump fast path fuses LoadInt+Sub and truncates dead code after Throw.
        let no_jump_throw = optimize_one(
            vec![
                Instr::Nop,
                Instr::LoadInt { dst: 1, imm: 9 },
                Instr::Sub {
                    dst: 0,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::Move { dst: 2, src: 0 },
                Instr::Throw { val: 2 },
                Instr::LoadInt { dst: 3, imm: 1 },
            ],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(
            no_jump_throw.code,
            vec![
                Instr::SubIntImm {
                    dst: 0,
                    lhs: 0,
                    imm: 9,
                },
                Instr::Move { dst: 2, src: 0 },
                Instr::Throw { val: 2 },
            ]
        );
    }

    #[test]
    fn remaps_jumps_at_and_above_stack_jump_cap() {
        fn build_and_verify(jump_count: usize) {
            let mut code = Vec::new();
            // Prefix instructions that shrink by 2 (1 self-move + 1 LoadInt+Add fusion).
            code.push(Instr::Move { dst: 0, src: 0 });
            code.push(Instr::LoadInt { dst: 1, imm: 1 });
            code.push(Instr::Add {
                dst: 0,
                lhs: 0,
                rhs: 1,
            });

            // Loop header at old_pc = 3 -> new_pc = 1.
            let loop_header_old = code.len() as u32;
            code.push(Instr::LoadUndef { dst: 4 });

            // Emit `jump_count - 1` conditional/fused jumps targeting the end return,
            // plus one final backward Jump to `loop_header_old` (total = `jump_count`).
            let exit_placeholder_indices_start = code.len();
            for i in 0..(jump_count - 1) {
                match i % 6 {
                    0 => code.push(Instr::JumpIfFalse { cond: 0, target: 0 }),
                    1 => code.push(Instr::JumpIfTrue { cond: 0, target: 0 }),
                    2 => code.push(Instr::JumpIfNullish { val: 0, target: 0 }),
                    3 => code.push(Instr::JumpIfNotNullish { val: 0, target: 0 }),
                    4 => {
                        code.push(Instr::Lt {
                            dst: 2,
                            lhs: 0,
                            rhs: 1,
                        });
                        code.push(Instr::JumpIfFalse { cond: 2, target: 0 });
                    }
                    _ => {
                        code.push(Instr::LoadInt { dst: 3, imm: 2 });
                        code.push(Instr::Lt {
                            dst: 2,
                            lhs: 0,
                            rhs: 3,
                        });
                        code.push(Instr::JumpIfFalse { cond: 2, target: 0 });
                    }
                }
            }
            let back_jump_old = code.len();
            code.push(Instr::Jump {
                target: loop_header_old,
            });
            // Dead instruction immediately after unconditional Jump.
            code.push(Instr::LoadInt { dst: 5, imm: 42 });
            // Exit target at end.
            let exit_old = code.len() as u32;
            code.push(Instr::Return { val: 0 });

            // Patch all forward jumps to target `exit_old`.
            for instr in &mut code[exit_placeholder_indices_start..back_jump_old] {
                match instr {
                    Instr::JumpIfFalse { target, .. }
                    | Instr::JumpIfTrue { target, .. }
                    | Instr::JumpIfNullish { target, .. }
                    | Instr::JumpIfNotNullish { target, .. } => *target = exit_old,
                    _ => {}
                }
            }

            let optimized = optimize_one(code, Vec::new(), Vec::new());
            // Expected layout:
            //   0: AddIntImm
            //   1: LoadUndef (loop header)
            //   2..(2 + jump_count - 1): conditional/fused jumps -> target = 2 + jump_count
            //   (1 + jump_count): Jump -> target = 1
            //   (2 + jump_count): Return
            let expected_exit = (2 + jump_count) as u32;
            assert_eq!(optimized.code.len(), 3 + jump_count);
            assert_eq!(
                optimized.code[0],
                Instr::AddIntImm {
                    dst: 0,
                    lhs: 0,
                    imm: 1,
                }
            );
            for instr in &optimized.code[2..(1 + jump_count)] {
                assert_eq!(jump_target(instr), Some(expected_exit));
            }
            assert_eq!(optimized.code[1 + jump_count], Instr::Jump { target: 1 });
            assert_eq!(optimized.code[2 + jump_count], Instr::Return { val: 0 });
        }

        // Exact stack jump-list capacity (32 live jumps).
        build_and_verify(STACK_JUMP_PCS_CAP);

        // One above stack capacity (33 live jumps -> triggers full-scan fallback).
        build_and_verify(STACK_JUMP_PCS_CAP + 1);

        // Well above stack capacity (48 live jumps).
        build_and_verify(48);
    }

    #[test]
    fn bitset_stack_boundary_and_heap_fallback_over_320_pcs() {
        // Exact stack bitset boundary: len = 319 -> needed = 320 (bit 319 in word 4).
        let mut boundary_code = Vec::with_capacity(319);
        boundary_code.push(Instr::Move { dst: 0, src: 0 });
        for _ in 0..315 {
            boundary_code.push(Instr::LoadUndef { dst: 2 });
        }
        // old_pc 316: Jump to old_pc 318 (skipping dead instruction at 317).
        boundary_code.push(Instr::Jump { target: 318 });
        boundary_code.push(Instr::LoadInt { dst: 3, imm: 1 });
        boundary_code.push(Instr::Return { val: 0 });
        assert_eq!(boundary_code.len(), STACK_SCRATCH_LEN - 1);

        let boundary_opt = optimize_one(
            boundary_code,
            vec![ExceptionHandler {
                try_start: 1,
                try_end: 319,
                catch_pc: 318,
                catch_reg: 4,
            }],
            Vec::new(),
        );
        // Self-move at 0 and dead LoadInt at 317 removed -> 317 instructions.
        assert_eq!(boundary_opt.code.len(), 317);
        assert_eq!(boundary_opt.code[315], Instr::Jump { target: 316 });
        assert_eq!(boundary_opt.handlers[0].try_start, 0);
        assert_eq!(boundary_opt.handlers[0].try_end, 317);
        assert_eq!(boundary_opt.handlers[0].catch_pc, 316);

        // Heap bitset fallback (> 320 PCs) with target bits > 320 blocking fusion,
        // resuming dead code, and remapping both ExceptionHandler and ReturnHandler.
        let mut large_code = Vec::with_capacity(400);
        for _ in 0..170 {
            large_code.push(Instr::LoadInt { dst: 1, imm: 1 });
            large_code.push(Instr::Add {
                dst: 0,
                lhs: 0,
                rhs: 1,
            });
        }
        // old_pc = 340 (> 320): LoadInt + Add where 341 is a jump target (must NOT fuse).
        let target_block_fusion = large_code.len() as u32 + 1; // 341
        large_code.push(Instr::LoadInt { dst: 1, imm: 2 });
        large_code.push(Instr::Add {
            dst: 0,
            lhs: 0,
            rhs: 1,
        });
        // old_pc = 342: JumpIfTrue to 341; old_pc = 343: Jump to 345 (skipping dead 344).
        large_code.push(Instr::JumpIfTrue {
            cond: 0,
            target: target_block_fusion,
        });
        let resume_pc = large_code.len() as u32 + 2; // 345
        large_code.push(Instr::Jump { target: resume_pc });
        large_code.push(Instr::LoadInt { dst: 5, imm: 77 });
        large_code.push(Instr::Return { val: 0 });
        let end_pc = large_code.len() as u32; // 346
        assert!(large_code.len() + 1 > STACK_SCRATCH_LEN);

        // Also test reusing OptimizerScratch across two >320-PC functions in one module
        // so stale target bits from the first function do not leak into the second.
        let mut second_large = Vec::with_capacity(360);
        for _ in 0..180 {
            second_large.push(Instr::LoadInt { dst: 1, imm: 1 });
            second_large.push(Instr::Add {
                dst: 0,
                lhs: 0,
                rhs: 1,
            });
        }
        second_large.push(Instr::Return { val: 0 });
        second_large.push(Instr::LoadInt { dst: 2, imm: 99 });

        let mut module = CompiledModule {
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: vec![
                make_proto(
                    large_code,
                    vec![ExceptionHandler {
                        try_start: 0,
                        try_end: resume_pc,
                        catch_pc: resume_pc,
                        catch_reg: 6,
                    }],
                    vec![ReturnHandler {
                        try_start: 2,
                        try_end: end_pc,
                        handler_pc: resume_pc,
                        ret_reg: 7,
                    }],
                ),
                make_proto(second_large, Vec::new(), Vec::new()),
            ],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        };
        optimize_module(&mut module);

        // First function: 170 fused AddIntImm + LoadInt(170) + Add(171) + JumpIfTrue(172)
        // + Jump(173) + Return(174) = 175 instructions.
        let f0 = &module.functions[0];
        assert_eq!(f0.code.len(), 175);
        assert_eq!(f0.code[170], Instr::LoadInt { dst: 1, imm: 2 });
        assert_eq!(
            f0.code[171],
            Instr::Add {
                dst: 0,
                lhs: 0,
                rhs: 1,
            }
        );
        assert_eq!(
            f0.code[172],
            Instr::JumpIfTrue {
                cond: 0,
                target: 171,
            }
        );
        assert_eq!(f0.code[173], Instr::Jump { target: 174 });
        assert_eq!(f0.code[174], Instr::Return { val: 0 });
        assert_eq!(f0.handlers[0].try_start, 0);
        assert_eq!(f0.handlers[0].try_end, 174);
        assert_eq!(f0.handlers[0].catch_pc, 174);
        assert_eq!(f0.return_handlers[0].try_start, 1);
        assert_eq!(f0.return_handlers[0].try_end, 175);
        assert_eq!(f0.return_handlers[0].handler_pc, 174);

        // Second function (>320 PCs, no jumps/handlers): 180 fused AddIntImm + Return = 181.
        let f1 = &module.functions[1];
        assert_eq!(f1.code.len(), 181);
        assert_eq!(f1.code[180], Instr::Return { val: 0 });
    }

    #[test]
    fn remaps_exception_and_return_handlers_without_jumps() {
        // No jump instructions at all, only ExceptionHandler and ReturnHandler.
        // Handler boundaries must block fusion, revive dead code, and remap accurately.
        let opt = optimize_one(
            vec![
                Instr::Move { dst: 0, src: 0 },
                Instr::LoadInt { dst: 1, imm: 5 },
                Instr::Add {
                    dst: 0,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::Throw { val: 0 },
                Instr::LoadInt { dst: 2, imm: 10 },
                Instr::LoadInt { dst: 3, imm: 1 },
                Instr::Add {
                    dst: 0,
                    lhs: 0,
                    rhs: 3,
                },
                Instr::Return { val: 0 },
            ],
            vec![ExceptionHandler {
                try_start: 1,
                try_end: 5,
                catch_pc: 5,
                catch_reg: 4,
            }],
            vec![ReturnHandler {
                try_start: 2,
                try_end: 8,
                handler_pc: 7,
                ret_reg: 5,
            }],
        );

        // old_pc 0: self-move removed
        // old_pc 1..2: LoadInt + Add NOT fused because old_pc 2 is return_handler.try_start
        // old_pc 3: Throw -> dead = true
        // old_pc 4: dead LoadInt removed
        // old_pc 5..6: LoadInt + Add fused -> AddIntImm (old_pc 5 is catch_pc -> live)
        // old_pc 7: Return (handler_pc)
        assert_eq!(
            opt.code,
            vec![
                Instr::LoadInt { dst: 1, imm: 5 },
                Instr::Add {
                    dst: 0,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::Throw { val: 0 },
                Instr::AddIntImm {
                    dst: 0,
                    lhs: 0,
                    imm: 1,
                },
                Instr::Return { val: 0 },
            ]
        );
        assert_eq!(opt.handlers[0].try_start, 0);
        assert_eq!(opt.handlers[0].try_end, 3);
        assert_eq!(opt.handlers[0].catch_pc, 3);
        assert_eq!(opt.return_handlers[0].try_start, 1);
        assert_eq!(opt.return_handlers[0].try_end, 5);
        assert_eq!(opt.return_handlers[0].handler_pc, 4);
    }
}
