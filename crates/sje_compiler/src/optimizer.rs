//! Ahead-of-time IR optimization passes: peephole fusion and jump compaction.

use crate::ir::{CompiledModule, FunctionProto, Instr};

/// Maximum function bytecode length that uses stack scratch buffers instead of
/// heap-allocated scratch vectors.
const STACK_MAX_CODE_LEN: usize = 256;
const STACK_SCRATCH_LEN: usize = STACK_MAX_CODE_LEN + 1;
/// Conservative traversal budget per dead-register query so large functions
/// never degrade to quadratic optimization time.
const MAX_DEAD_REG_STEPS: usize = 512;

struct DeadRegScratch {
    visited_gen: Vec<u32>,
    gen_id: u32,
    worklist: Vec<usize>,
}

impl DeadRegScratch {
    fn new() -> Self {
        Self {
            visited_gen: Vec::new(),
            gen_id: 0,
            worklist: Vec::new(),
        }
    }

    fn next_gen(&mut self, len: usize) -> u32 {
        if self.visited_gen.len() < len {
            self.visited_gen.resize(len, 0);
        }
        if self.gen_id == u32::MAX {
            self.visited_gen.fill(0);
            self.gen_id = 1;
        } else {
            self.gen_id += 1;
        }
        self.gen_id
    }
}

struct OptimizerScratch {
    is_target: Vec<bool>,
    pc_map: Vec<u32>,
    dead: DeadRegScratch,
}

/// Runs all AOT optimization passes over every function in `module`.
pub fn optimize_module(module: &mut CompiledModule) {
    let mut scratch = OptimizerScratch {
        is_target: Vec::new(),
        pc_map: Vec::new(),
        dead: DeadRegScratch::new(),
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
        run_peephole_pass(func, is_target, &mut scratch.dead);
        if has_jumps || !func.handlers.is_empty() || !func.return_handlers.is_empty() {
            let mut pc_map = [0u32; STACK_SCRATCH_LEN];
            compact_and_remap(func, is_target, &mut pc_map[..needed], has_jumps);
        } else {
            compact_without_targets(&mut func.code);
        }
    } else {
        scratch.is_target.clear();
        scratch.is_target.resize(needed, false);
        let is_target = &mut scratch.is_target[..needed];
        let has_jumps = mark_targets(func, is_target);
        run_peephole_pass(func, is_target, &mut scratch.dead);
        if has_jumps || !func.handlers.is_empty() || !func.return_handlers.is_empty() {
            scratch.pc_map.resize(needed, 0);
            compact_and_remap(func, is_target, &mut scratch.pc_map[..needed], has_jumps);
        } else {
            compact_without_targets(&mut func.code);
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

fn run_peephole_pass(func: &mut FunctionProto, is_target: &[bool], dead: &mut DeadRegScratch) {
    // Pass 1: Peephole instruction fusion (replacing fused instructions with Nop
    // first so all offsets remain valid until compaction).
    // Dispatch on `code[i]` first so non-matching instructions never touch
    // `code[i + 1]` or `is_target[i + 1]`.
    let len = func.code.len();
    let mut i = 0;
    while i < len {
        match func.code[i] {
            Instr::LoadInt { dst: tmp, imm } => {
                if i + 1 < len
                    && !is_target[i + 1]
                    && let Ok(imm16) = i16::try_from(imm)
                {
                    match func.code[i + 1] {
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
                                } = func.code[i + 2]
                                && jcond == cond
                                && reg_is_dead_after_branch(func, dead, i + 1, i + 2, target, tmp)
                                && (cond == tmp
                                    || reg_is_dead_after_branch(
                                        func,
                                        dead,
                                        i + 1,
                                        i + 2,
                                        target,
                                        cond,
                                    ))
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
                        }
                        // LoadInt { dst: t, imm } + Add { dst, lhs, rhs: t } -> AddIntImm
                        Instr::Add { dst, lhs, rhs }
                            if rhs == tmp
                                && lhs != tmp
                                && reg_is_dead_after_binop(func, dead, i + 1, dst, tmp) =>
                        {
                            func.code[i] = Instr::AddIntImm {
                                dst,
                                lhs,
                                imm: imm16,
                            };
                            func.code[i + 1] = Instr::Nop;
                            i += 2;
                            continue;
                        }
                        // LoadInt { dst: t, imm } + Sub { dst, lhs, rhs: t } -> SubIntImm
                        Instr::Sub { dst, lhs, rhs }
                            if rhs == tmp
                                && lhs != tmp
                                && reg_is_dead_after_binop(func, dead, i + 1, dst, tmp) =>
                        {
                            func.code[i] = Instr::SubIntImm {
                                dst,
                                lhs,
                                imm: imm16,
                            };
                            func.code[i + 1] = Instr::Nop;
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
                    && let Instr::JumpIfFalse { cond, target } = func.code[i + 1]
                    && c == cond
                    && reg_is_dead_after_branch(func, dead, i, i + 1, target, c)
                {
                    func.code[i] = Instr::LtJumpFalse { lhs, rhs, target };
                    func.code[i + 1] = Instr::Nop;
                    i += 2;
                    continue;
                }
            }
            // Le + JumpIfFalse -> LeJumpFalse
            Instr::Le { dst: c, lhs, rhs } => {
                if i + 1 < len
                    && !is_target[i + 1]
                    && let Instr::JumpIfFalse { cond, target } = func.code[i + 1]
                    && c == cond
                    && reg_is_dead_after_branch(func, dead, i, i + 1, target, c)
                {
                    func.code[i] = Instr::LeJumpFalse { lhs, rhs, target };
                    func.code[i + 1] = Instr::Nop;
                    i += 2;
                    continue;
                }
            }
            // Redundant self-move elimination
            Instr::Move { dst, src } if dst == src => {
                func.code[i] = Instr::Nop;
            }
            _ => {}
        }
        i += 1;
    }
}

fn reg_is_dead_after_binop(
    func: &FunctionProto,
    dead: &mut DeadRegScratch,
    binop_pc: usize,
    dst: u16,
    tmp: u16,
) -> bool {
    let mut seeds = [0usize; 8];
    let mut seed_len = 0usize;
    let mut overflow_seeds: Vec<usize> = Vec::new();
    let mut push_seed = |pc: usize| {
        if seed_len < seeds.len() {
            seeds[seed_len] = pc;
            seed_len += 1;
        } else {
            overflow_seeds.push(pc);
        }
    };

    if dst != tmp {
        push_seed(binop_pc + 1);
    }
    for h in &func.handlers {
        if (h.try_start as usize) <= binop_pc && binop_pc < (h.try_end as usize) {
            push_seed(h.catch_pc as usize);
        }
    }
    if seed_len == 0 && overflow_seeds.is_empty() {
        return true;
    }
    reg_is_dead_from_seeds(func, dead, &seeds[..seed_len], &overflow_seeds, tmp)
}

fn reg_is_dead_after_branch(
    func: &FunctionProto,
    dead: &mut DeadRegScratch,
    cmp_pc: usize,
    jump_pc: usize,
    target: u32,
    reg: u16,
) -> bool {
    let mut seeds = [0usize; 8];
    let mut seed_len = 0usize;
    let mut overflow_seeds: Vec<usize> = Vec::new();
    let mut push_seed = |pc: usize| {
        if seed_len < seeds.len() {
            seeds[seed_len] = pc;
            seed_len += 1;
        } else {
            overflow_seeds.push(pc);
        }
    };

    push_seed(jump_pc + 1);
    push_seed(target as usize);
    for h in &func.handlers {
        if (h.try_start as usize) <= cmp_pc && cmp_pc < (h.try_end as usize) {
            push_seed(h.catch_pc as usize);
        }
    }
    reg_is_dead_from_seeds(func, dead, &seeds[..seed_len], &overflow_seeds, reg)
}

fn reg_is_dead_from_seeds(
    func: &FunctionProto,
    dead: &mut DeadRegScratch,
    seeds: &[usize],
    overflow_seeds: &[usize],
    reg: u16,
) -> bool {
    let code = &func.code;
    let len = code.len();
    let mut stack_visited = [0u64; 5];
    let use_stack = len <= stack_visited.len() * 64;
    let gen_id = if use_stack { 0 } else { dead.next_gen(len) };

    dead.worklist.clear();
    dead.worklist.extend_from_slice(seeds);
    dead.worklist.extend_from_slice(overflow_seeds);

    let mut steps = 0usize;
    while let Some(pc) = dead.worklist.pop() {
        if pc >= len {
            continue;
        }
        if use_stack {
            let word = pc >> 6;
            let bit = 1u64 << (pc & 63);
            if (stack_visited[word] & bit) != 0 {
                continue;
            }
            stack_visited[word] |= bit;
        } else {
            if dead.visited_gen[pc] == gen_id {
                continue;
            }
            dead.visited_gen[pc] = gen_id;
        }
        steps += 1;
        if steps > MAX_DEAD_REG_STEPS {
            return false;
        }

        let instr = code[pc];
        if instr_reads_reg(&instr, reg) {
            return false;
        }
        if !func.handlers.is_empty() && instr_may_throw(&instr) {
            for h in &func.handlers {
                if (h.try_start as usize) <= pc && pc < (h.try_end as usize) {
                    dead.worklist.push(h.catch_pc as usize);
                }
            }
        }
        match instr {
            Instr::Return { .. } => {
                for rh in &func.return_handlers {
                    if (rh.try_start as usize) <= pc && pc < (rh.try_end as usize) {
                        dead.worklist.push(rh.handler_pc as usize);
                    }
                }
            }
            Instr::Throw { .. } | Instr::ThrowTypeError { .. } => {}
            Instr::Jump { target } => {
                dead.worklist.push(target as usize);
            }
            _ => {
                if instr_writes_reg(&instr, reg) {
                    continue;
                }
                if let Some(t) = jump_target(&instr) {
                    dead.worklist.push(t as usize);
                }
                dead.worklist.push(pc + 1);
            }
        }
    }
    true
}

#[inline]
fn reg_in_range(reg: u16, start: u16, count: u16) -> bool {
    let r = usize::from(reg);
    let s = usize::from(start);
    r >= s && r < s + usize::from(count)
}

#[inline]
fn instr_reads_reg(instr: &Instr, reg: u16) -> bool {
    match *instr {
        Instr::LoadConst { .. }
        | Instr::LoadInt { .. }
        | Instr::LoadUndef { .. }
        | Instr::LoadNull { .. }
        | Instr::LoadTrue { .. }
        | Instr::LoadFalse { .. }
        | Instr::LoadThis { .. }
        | Instr::GetGlobal { .. }
        | Instr::GetGlobalOrUndef { .. }
        | Instr::GetUpval { .. }
        | Instr::GetLocalCell { .. }
        | Instr::ReboxLocalCell { .. }
        | Instr::LoadNewTarget { .. }
        | Instr::LoadArguments { .. }
        | Instr::Jump { .. }
        | Instr::NewObject { .. }
        | Instr::GetTemplateObject { .. }
        | Instr::GetSuperProp { .. }
        | Instr::AllocPrivateBrand { .. }
        | Instr::PopWith
        | Instr::GetWithVar { .. }
        | Instr::ThrowTypeError { .. }
        | Instr::MakeClosure { .. }
        | Instr::NewRegExp { .. }
        | Instr::ImportModule { .. }
        | Instr::LoadImportMeta { .. }
        | Instr::Nop => false,

        Instr::Move { src, .. }
        | Instr::SetGlobal { src, .. }
        | Instr::SetUpval { src, .. }
        | Instr::SetLocalCell { src, .. }
        | Instr::Neg { src, .. }
        | Instr::BitNot { src, .. }
        | Instr::ToNumber { src, .. }
        | Instr::ToString { src, .. }
        | Instr::Not { src, .. }
        | Instr::TypeOf { src, .. }
        | Instr::ToPropKey { src, .. }
        | Instr::SetWithVar { src, .. }
        | Instr::GetIterator { src, .. } => reg == src,

        Instr::AddIntImm { lhs, .. }
        | Instr::SubIntImm { lhs, .. }
        | Instr::LtIntImmJumpFalse { lhs, .. } => reg == lhs,

        Instr::Inc { reg: r } | Instr::Dec { reg: r } | Instr::Dispose { reg: r, .. } => reg == r,

        Instr::JumpIfFalse { cond, .. } | Instr::JumpIfTrue { cond, .. } => reg == cond,
        Instr::JumpIfNullish { val, .. }
        | Instr::JumpIfNotNullish { val, .. }
        | Instr::Return { val }
        | Instr::Throw { val }
        | Instr::Yield { val, .. }
        | Instr::Await { val, .. }
        | Instr::ExportBinding { val, .. } => reg == val,

        Instr::GetProp { obj, .. }
        | Instr::ObjectKeys { obj, .. }
        | Instr::FreezeObject { obj }
        | Instr::PushWith { obj } => reg == obj,

        Instr::GetSuperElem { key, .. } => reg == key,
        Instr::IterStep { iter, .. } | Instr::IterClose { iter } => reg == iter,
        Instr::ReexportBinding { ns, .. } | Instr::ExportStar { ns } => reg == ns,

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
        | Instr::LeJumpFalse { lhs, rhs, .. } => reg == lhs || reg == rhs,

        Instr::ArrayPush { arr, val } => reg == arr || reg == val,
        Instr::ArraySpread { arr, src } => reg == arr || reg == src,
        Instr::ObjectSpread { obj, src } => reg == obj || reg == src,
        Instr::SetProp { obj, val, .. } | Instr::DefineOwnProp { obj, val, .. } => {
            reg == obj || reg == val
        }
        Instr::GetElem { obj, key, .. } | Instr::DeleteElem { obj, key, .. } => {
            reg == obj || reg == key
        }
        Instr::SetElem { obj, key, val } | Instr::DefineDataProp { obj, key, val } => {
            reg == obj || reg == key || reg == val
        }
        Instr::SetProto { obj, proto } => reg == obj || reg == proto,
        Instr::DefineAccessor { obj, key, func, .. } => reg == obj || reg == key || reg == func,
        Instr::SetHomeObject { func, home } => reg == func || reg == home,
        Instr::SetSuperCtor { func, super_ctor } => reg == func || reg == super_ctor,
        Instr::SetFieldInit { func, init_fn } => reg == func || reg == init_fn,
        Instr::DefinePrivate {
            obj, brand, val, ..
        }
        | Instr::SetPrivate {
            obj, brand, val, ..
        } => reg == obj || reg == brand || reg == val,
        Instr::GetPrivate { obj, brand, .. } | Instr::HasPrivate { obj, brand, .. } => {
            reg == obj || reg == brand
        }
        Instr::MakeSuppressedError {
            error, suppressed, ..
        } => reg == error || reg == suppressed,
        Instr::DynamicImport { spec, opts, .. } => reg == spec || reg == opts,

        Instr::NewArray { start, count, .. } => reg_in_range(reg, start, count),
        Instr::SuperCall {
            args_start, argc, ..
        }
        | Instr::CallKnown {
            args_start, argc, ..
        } => reg_in_range(reg, args_start, argc),
        Instr::Call {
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
        Instr::CallWithThis {
            callee,
            this_reg,
            args_start,
            argc,
            ..
        } => reg == callee || reg == this_reg || reg_in_range(reg, args_start, argc),
        Instr::CallMethod {
            obj,
            args_start,
            argc,
            ..
        } => reg == obj || reg_in_range(reg, args_start, argc),
        Instr::CallSpread {
            callee,
            this_reg,
            args_arr,
            ..
        } => reg == callee || reg == this_reg || reg == args_arr,
    }
}

#[inline]
fn instr_writes_reg(instr: &Instr, reg: u16) -> bool {
    match *instr {
        Instr::LoadConst { dst, .. }
        | Instr::LoadInt { dst, .. }
        | Instr::LoadUndef { dst }
        | Instr::LoadNull { dst }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst }
        | Instr::LoadThis { dst }
        | Instr::Move { dst, .. }
        | Instr::GetGlobal { dst, .. }
        | Instr::GetGlobalOrUndef { dst, .. }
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
        | Instr::GetTemplateObject { dst, .. }
        | Instr::SuperCall { dst, .. }
        | Instr::GetSuperProp { dst, .. }
        | Instr::GetSuperElem { dst, .. }
        | Instr::AllocPrivateBrand { dst }
        | Instr::GetPrivate { dst, .. }
        | Instr::HasPrivate { dst, .. }
        | Instr::GetWithVar { dst, .. }
        | Instr::MakeSuppressedError { dst, .. }
        | Instr::MakeClosure { dst, .. }
        | Instr::Call { dst, .. }
        | Instr::CallWithThis { dst, .. }
        | Instr::CallMethod { dst, .. }
        | Instr::CallKnown { dst, .. }
        | Instr::CallSpread { dst, .. }
        | Instr::Construct { dst, .. }
        | Instr::GetIterator { dst, .. }
        | Instr::Yield { dst, .. }
        | Instr::Await { dst, .. }
        | Instr::NewRegExp { dst, .. }
        | Instr::ImportModule { dst, .. }
        | Instr::DynamicImport { dst, .. }
        | Instr::LoadImportMeta { dst } => reg == dst,

        Instr::SetWithVar { handled, .. } => reg == handled,
        Instr::IterStep {
            dst_val, dst_done, ..
        } => reg == dst_val || reg == dst_done,

        Instr::SetGlobal { .. }
        | Instr::SetUpval { .. }
        | Instr::SetLocalCell { .. }
        | Instr::ReboxLocalCell { .. }
        | Instr::Inc { .. }
        | Instr::Dec { .. }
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
        | Instr::FreezeObject { .. }
        | Instr::SetHomeObject { .. }
        | Instr::SetSuperCtor { .. }
        | Instr::SetFieldInit { .. }
        | Instr::DefinePrivate { .. }
        | Instr::SetPrivate { .. }
        | Instr::PushWith { .. }
        | Instr::PopWith
        | Instr::Dispose { .. }
        | Instr::ThrowTypeError { .. }
        | Instr::Return { .. }
        | Instr::Throw { .. }
        | Instr::IterClose { .. }
        | Instr::ExportBinding { .. }
        | Instr::ReexportBinding { .. }
        | Instr::ExportStar { .. }
        | Instr::Nop => false,
    }
}

#[inline]
fn instr_may_throw(instr: &Instr) -> bool {
    !matches!(
        *instr,
        Instr::LoadConst { .. }
            | Instr::LoadInt { .. }
            | Instr::LoadUndef { .. }
            | Instr::LoadNull { .. }
            | Instr::LoadTrue { .. }
            | Instr::LoadFalse { .. }
            | Instr::LoadThis { .. }
            | Instr::Move { .. }
            | Instr::Jump { .. }
            | Instr::JumpIfFalse { .. }
            | Instr::JumpIfTrue { .. }
            | Instr::JumpIfNullish { .. }
            | Instr::JumpIfNotNullish { .. }
            | Instr::Nop
    )
}

/// Fused dead-code elimination and in-place compaction for functions with no
/// jump targets or exception/return handlers.
fn compact_without_targets(code: &mut Vec<Instr>) {
    let old_len = code.len();
    let mut write_pc = 0usize;
    for old_pc in 0..old_len {
        let instr = code[old_pc];
        if matches!(instr, Instr::Nop) {
            continue;
        }
        if write_pc != old_pc {
            code[write_pc] = instr;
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
        }
        write_pc += 1;
    }
    pc_map[old_len] = write_pc as u32;

    if write_pc == old_len {
        // No instructions were removed; all PCs are unchanged.
        return;
    }

    func.code.truncate(write_pc);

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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_proto(code: Vec<Instr>, num_regs: u16) -> FunctionProto {
        FunctionProto {
            name_str: 0,
            arity: 2,
            has_rest: false,
            is_arrow: false,
            is_generator: false,
            is_async: false,
            uses_arguments: false,
            num_regs,
            num_local_cells: 0,
            captured_params: Vec::new(),
            upvalues: Vec::new(),
            ic_count: 0,
            handlers: Vec::new(),
            return_handlers: Vec::new(),
            code,
        }
    }

    #[test]
    fn dead_reg_query_respects_traversal_budget() {
        let mut short_fn = make_proto(
            vec![
                Instr::Lt {
                    dst: 2,
                    lhs: 0,
                    rhs: 1,
                },
                Instr::JumpIfFalse { cond: 2, target: 2 },
                Instr::Return { val: 0 },
            ],
            3,
        );
        let mut scratch = OptimizerScratch {
            is_target: Vec::new(),
            pc_map: Vec::new(),
            dead: DeadRegScratch::new(),
        };
        optimize_function(&mut short_fn, &mut scratch);
        assert!(matches!(short_fn.code[0], Instr::LtJumpFalse { .. }));

        let mut long_code = Vec::with_capacity(MAX_DEAD_REG_STEPS + 16);
        long_code.push(Instr::Lt {
            dst: 2,
            lhs: 0,
            rhs: 1,
        });
        long_code.push(Instr::JumpIfFalse { cond: 2, target: 2 });
        for _ in 0..(MAX_DEAD_REG_STEPS + 8) {
            long_code.push(Instr::LoadInt { dst: 3, imm: 1 });
        }
        long_code.push(Instr::Return { val: 0 });
        let mut long_fn = make_proto(long_code, 4);
        optimize_function(&mut long_fn, &mut scratch);
        assert!(matches!(long_fn.code[0], Instr::Lt { dst: 2, .. }));
        assert!(matches!(
            long_fn.code[1],
            Instr::JumpIfFalse { cond: 2, .. }
        ));
    }
}
