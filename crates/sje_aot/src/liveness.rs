//! Register analyses of native-eligible functions that choose which registers
//! a runtime call must root: the registers that the call reads or that are
//! live after it, except the registers that cannot hold a heap reference and
//! the registers that still hold an argument or `this`, which the caller roots.

use sje_compiler::{ConstValue, FunctionProto, Instr};

/// Flat table of fixed-size register bit sets, one row per bytecode instruction.
#[derive(Default)]
pub(crate) struct RegSetTable {
    words: Vec<u64>,
    stride: usize,
}

impl RegSetTable {
    fn reset_zeroed(&mut self, rows: usize, stride: usize) {
        self.words.clear();
        self.words.resize(rows * stride, 0);
        self.stride = stride;
    }

    #[inline]
    fn row(&self, idx: usize) -> &[u64] {
        let start = idx * self.stride;
        &self.words[start..start + self.stride]
    }

    #[inline]
    fn row_mut(&mut self, idx: usize) -> &mut [u64] {
        let start = idx * self.stride;
        &mut self.words[start..start + self.stride]
    }

    /// Returns `true` if register `reg` is set in row `pc`, or conservatively
    /// returns `true` when the table is empty (uncomputed).
    #[inline]
    pub(crate) fn contains_or_unknown(&self, pc: usize, reg: u16) -> bool {
        if self.stride == 0 {
            return true;
        }
        slice_contains(self.row(pc), reg)
    }

    /// Iterates the registers in row `pc` below `num_regs`, in ascending order.
    #[inline]
    pub(crate) fn iter_row(&self, pc: usize, num_regs: usize) -> RegSetIter<'_> {
        let row = self.row(pc);
        let current = row.first().copied().unwrap_or(0);
        RegSetIter {
            words: row,
            word_idx: 0,
            current,
            num_regs,
        }
    }

    /// Returns the number of registers set in row `pc` below `num_regs`.
    #[inline]
    pub(crate) fn count_row(&self, pc: usize, num_regs: usize) -> usize {
        let row = self.row(pc);
        let mut total = 0usize;
        for (i, &w) in row.iter().enumerate() {
            let base = i * 64;
            if base >= num_regs {
                break;
            }
            let rem = num_regs - base;
            let masked = if rem >= 64 {
                w
            } else {
                w & ((1u64 << rem) - 1)
            };
            total += masked.count_ones() as usize;
        }
        total
    }
}

/// Ascending iterator over set register bits in one row of [`RegSetTable`].
pub(crate) struct RegSetIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
    num_regs: usize,
}

impl Iterator for RegSetIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.current = self.words[self.word_idx];
        }
        let tz = self.current.trailing_zeros() as usize;
        self.current &= self.current - 1;
        let reg = self.word_idx * 64 + tz;
        if reg < self.num_regs {
            Some(reg)
        } else {
            self.current = 0;
            self.word_idx = self.words.len();
            None
        }
    }
}

#[inline]
fn slice_insert(words: &mut [u64], reg: u16) {
    let reg = reg as usize;
    if let Some(word) = words.get_mut(reg / 64) {
        *word |= 1 << (reg % 64);
    }
}

#[inline]
fn slice_contains(words: &[u64], reg: u16) -> bool {
    let reg = reg as usize;
    words
        .get(reg / 64)
        .is_some_and(|word| word & (1 << (reg % 64)) != 0)
}

#[inline]
fn slice_set(words: &mut [u64], reg: u16, value: bool) {
    let reg = reg as usize;
    if let Some(word) = words.get_mut(reg / 64) {
        if value {
            *word |= 1 << (reg % 64);
        } else {
            *word &= !(1 << (reg % 64));
        }
    }
}

#[inline]
fn slice_union_with(dst: &mut [u64], src: &[u64]) {
    for (a, &b) in dst.iter_mut().zip(src) {
        *a |= b;
    }
}

#[inline]
fn slice_intersect_with(dst: &mut [u64], src: &[u64]) -> bool {
    let mut changed = false;
    for (a, &b) in dst.iter_mut().zip(src) {
        let next = *a & b;
        if next != *a {
            *a = next;
            changed = true;
        }
    }
    changed
}

#[inline]
fn slice_copy_from(dst: &mut [u64], src: &[u64]) -> bool {
    let mut changed = false;
    for (a, &b) in dst.iter_mut().zip(src) {
        if *a != b {
            *a = b;
            changed = true;
        }
    }
    changed
}

/// Register definition effect of one bytecode instruction.
#[derive(Clone, Copy)]
enum InstrDef {
    None,
    Reg(u16),
    /// Instruction that native code never lowers; treated conservatively.
    Unknown,
}

/// Records the registers that `instr` reads into `uses` and returns its
/// register definition effect.
fn uses_and_def(instr: Instr, uses: &mut [u64]) -> InstrDef {
    let range = |set: &mut [u64], start: u16, count: u16| {
        for r in start..start.saturating_add(count) {
            slice_insert(set, r);
        }
    };
    match instr {
        Instr::LoadConst { dst, .. }
        | Instr::LoadInt { dst, .. }
        | Instr::LoadUndef { dst }
        | Instr::LoadNull { dst }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst }
        | Instr::LoadThis { dst }
        | Instr::GetGlobal { dst, .. }
        | Instr::GetUpval { dst, .. }
        | Instr::NewObject { dst, .. }
        | Instr::MakeClosure { dst, .. } => InstrDef::Reg(dst),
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
        | Instr::ToPropKey { dst, src }
        | Instr::ObjectKeys { dst, obj: src } => {
            slice_insert(uses, src);
            InstrDef::Reg(dst)
        }
        Instr::SetGlobal { src, .. }
        | Instr::InitGlobal { src, .. }
        | Instr::SetUpval { src, .. } => {
            slice_insert(uses, src);
            InstrDef::None
        }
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
        } => {
            slice_insert(uses, lhs);
            slice_insert(uses, rhs);
            InstrDef::Reg(dst)
        }
        Instr::Inc { reg } | Instr::Dec { reg } => {
            slice_insert(uses, reg);
            InstrDef::Reg(reg)
        }
        Instr::Jump { .. } | Instr::Nop | Instr::CoerceThis => InstrDef::None,
        Instr::JumpIfFalse { cond: reg, .. }
        | Instr::JumpIfTrue { cond: reg, .. }
        | Instr::JumpIfNullish { val: reg, .. }
        | Instr::JumpIfNotNullish { val: reg, .. }
        | Instr::LtIntImmJumpFalse { lhs: reg, .. }
        | Instr::Return { val: reg }
        | Instr::Throw { val: reg } => {
            slice_insert(uses, reg);
            InstrDef::None
        }
        Instr::LtJumpFalse { lhs, rhs, .. }
        | Instr::LeJumpFalse { lhs, rhs, .. }
        | Instr::ArrayPush { arr: lhs, val: rhs }
        | Instr::ArraySpread { arr: lhs, src: rhs }
        | Instr::ObjectSpread { obj: lhs, src: rhs }
        | Instr::SetProp {
            obj: lhs, val: rhs, ..
        }
        | Instr::DefineOwnProp {
            obj: lhs, val: rhs, ..
        }
        | Instr::SetProto {
            obj: lhs,
            proto: rhs,
        }
        | Instr::SetFunctionName {
            func: lhs,
            key: rhs,
            ..
        } => {
            slice_insert(uses, lhs);
            slice_insert(uses, rhs);
            InstrDef::None
        }
        Instr::SetElem { obj, key, val } | Instr::DefineDataProp { obj, key, val } => {
            slice_insert(uses, obj);
            slice_insert(uses, key);
            slice_insert(uses, val);
            InstrDef::None
        }
        Instr::ToElemKey { obj, key } => {
            slice_insert(uses, obj);
            slice_insert(uses, key);
            InstrDef::Reg(key)
        }
        Instr::ForInHas {
            state,
            obj,
            key,
            idx,
        } => {
            // `state` holds no heap value, so it needs no root. Its value before the
            // first key is ignored.
            slice_insert(uses, obj);
            slice_insert(uses, key);
            slice_insert(uses, idx);
            InstrDef::Reg(state)
        }
        Instr::DefineAccessor { obj, key, func, .. }
        | Instr::DefineMethod { obj, key, func, .. } => {
            slice_insert(uses, obj);
            slice_insert(uses, key);
            slice_insert(uses, func);
            InstrDef::None
        }
        Instr::NewArray { dst, start, count } => {
            range(uses, start, count);
            InstrDef::Reg(dst)
        }
        Instr::CallKnown {
            dst,
            args_start,
            argc,
            ..
        } => {
            range(uses, args_start, argc);
            InstrDef::Reg(dst)
        }
        Instr::Call {
            dst,
            callee,
            args_start,
            argc,
        }
        | Instr::DirectEval {
            dst,
            callee,
            args_start,
            argc,
            ..
        }
        | Instr::Construct {
            dst,
            callee,
            args_start,
            argc,
        }
        | Instr::CallMethod {
            dst,
            obj: callee,
            args_start,
            argc,
            ..
        } => {
            slice_insert(uses, callee);
            range(uses, args_start, argc);
            InstrDef::Reg(dst)
        }
        Instr::ConstructSpread {
            dst,
            callee,
            args_arr,
        } => {
            slice_insert(uses, callee);
            slice_insert(uses, args_arr);
            InstrDef::Reg(dst)
        }
        Instr::CallSpread {
            dst,
            callee,
            this_reg,
            args_arr,
        } => {
            slice_insert(uses, callee);
            slice_insert(uses, this_reg);
            slice_insert(uses, args_arr);
            InstrDef::Reg(dst)
        }
        _ => {
            uses.fill(u64::MAX);
            InstrDef::Unknown
        }
    }
}

/// Successor program counters of the instruction at `pc`.
#[inline]
fn successors(code: &[Instr], pc: usize) -> [Option<usize>; 2] {
    let next = (pc + 1 < code.len()).then_some(pc + 1);
    match code[pc] {
        Instr::Return { .. } | Instr::Throw { .. } => [None, None],
        Instr::Jump { target } => [Some(target as usize), None],
        Instr::JumpIfFalse { target, .. }
        | Instr::JumpIfTrue { target, .. }
        | Instr::JumpIfNullish { target, .. }
        | Instr::JumpIfNotNullish { target, .. }
        | Instr::LtJumpFalse { target, .. }
        | Instr::LeJumpFalse { target, .. }
        | Instr::LtIntImmJumpFalse { target, .. } => [Some(target as usize), next],
        _ => [next, None],
    }
}

/// Updates `known`, the registers known to hold a number, boolean,
/// `undefined`, or `null`, for the effect of `instr`.
fn transfer_non_heap(instr: Instr, def: InstrDef, constants: &[ConstValue], known: &mut [u64]) {
    let numeric =
        |known: &[u64], a: u16, b: u16| slice_contains(known, a) || slice_contains(known, b);
    match instr {
        Instr::LoadConst { dst, idx } => {
            let non_heap = matches!(
                constants.get(idx as usize),
                Some(
                    ConstValue::Int(_)
                        | ConstValue::Float(_)
                        | ConstValue::Bool(_)
                        | ConstValue::Null
                        | ConstValue::Undefined
                )
            );
            slice_set(known, dst, non_heap);
        }
        Instr::LoadInt { dst, .. }
        | Instr::LoadUndef { dst }
        | Instr::LoadNull { dst }
        | Instr::LoadTrue { dst }
        | Instr::LoadFalse { dst }
        | Instr::SubIntImm { dst, .. }
        | Instr::Ushr { dst, .. }
        | Instr::Not { dst, .. }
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
        | Instr::ForInHas { state: dst, .. } => slice_set(known, dst, true),
        // A numeric operator yields a Number or a BigInt. With a non-heap
        // operand it yields a Number, or throws for a BigInt operand.
        Instr::Sub { dst, lhs, rhs }
        | Instr::Mul { dst, lhs, rhs }
        | Instr::Div { dst, lhs, rhs }
        | Instr::Rem { dst, lhs, rhs }
        | Instr::Pow { dst, lhs, rhs }
        | Instr::BitAnd { dst, lhs, rhs }
        | Instr::BitOr { dst, lhs, rhs }
        | Instr::BitXor { dst, lhs, rhs }
        | Instr::Shl { dst, lhs, rhs }
        | Instr::Shr { dst, lhs, rhs } => {
            let value = numeric(known, lhs, rhs);
            slice_set(known, dst, value);
        }
        // `+` concatenates when an operand converts to a string.
        Instr::Add { dst, lhs, rhs } => {
            let value = slice_contains(known, lhs) && slice_contains(known, rhs);
            slice_set(known, dst, value);
        }
        Instr::Move { dst, src }
        | Instr::AddIntImm { dst, lhs: src, .. }
        | Instr::Neg { dst, src }
        | Instr::BitNot { dst, src }
        | Instr::ToNumber { dst, src }
        | Instr::ToNumeric { dst, src } => {
            let value = slice_contains(known, src);
            slice_set(known, dst, value);
        }
        // `++` and `--` keep a Number a Number.
        Instr::Inc { .. } | Instr::Dec { .. } => {}
        _ => match def {
            InstrDef::None => {}
            InstrDef::Reg(r) => slice_set(known, r, false),
            InstrDef::Unknown => known.fill(0),
        },
    }
}

/// Updates `caller_rooted`, the registers known to hold an unchanged argument
/// or `this` (both rooted by the caller), for the effect of `instr`.
fn transfer_caller_rooted(instr: Instr, def: InstrDef, caller_rooted: &mut [u64]) {
    match instr {
        Instr::Move { dst, src } => {
            let value = slice_contains(caller_rooted, src);
            slice_set(caller_rooted, dst, value);
        }
        Instr::LoadThis { dst } => {
            slice_set(caller_rooted, dst, true);
        }
        _ => match def {
            InstrDef::None => {}
            InstrDef::Reg(r) => slice_set(caller_rooted, r, false),
            InstrDef::Unknown => caller_rooted.fill(0),
        },
    }
}

/// Updates `known`, the registers known to hold a non-exotic heap value
/// (`NewObject`, `NewArray`, or `MakeClosure`), for which `DefineOwnProp`
/// cannot invoke JavaScript (`Proxy` traps or `TypedArray` coercions) and
/// therefore cannot trigger GC.
fn transfer_non_exotic(instr: Instr, def: InstrDef, known: &mut [u64]) {
    match instr {
        Instr::NewObject { dst, .. }
        | Instr::NewArray { dst, .. }
        | Instr::MakeClosure { dst, .. } => {
            slice_set(known, dst, true);
        }
        Instr::Move { dst, src } => {
            let value = slice_contains(known, src);
            slice_set(known, dst, value);
        }
        _ => match def {
            InstrDef::None => {}
            InstrDef::Reg(r) => slice_set(known, r, false),
            InstrDef::Unknown => known.fill(0),
        },
    }
}

/// Solves a forward "known on every path" analysis in place into `state_in`:
/// `entry` holds before the first instruction, and `transfer` applies the
/// effect of one instruction.
///
/// When `has_backward_jump` is `false`, all CFG edges go strictly forward, so a
/// single forward pass reaches the exact fixed point.
fn forward_must_into<F>(
    code: &[Instr],
    has_backward_jump: bool,
    state_in: &mut RegSetTable,
    entry: &[u64],
    scratch: &mut [u64],
    mut transfer: F,
) where
    F: FnMut(usize, Instr, &mut [u64]),
{
    if code.is_empty() {
        return;
    }
    state_in.words.fill(u64::MAX);
    state_in.row_mut(0).copy_from_slice(entry);

    let mut changed = true;
    while changed {
        changed = false;
        for (pc, &instr) in code.iter().enumerate() {
            scratch.copy_from_slice(state_in.row(pc));
            transfer(pc, instr, scratch);
            for succ in successors(code, pc).into_iter().flatten() {
                if succ < code.len() && slice_intersect_with(state_in.row_mut(succ), scratch) {
                    changed = true;
                }
            }
        }
        if !has_backward_jump {
            break;
        }
    }
}

/// Reusable scratch storage for [`LivenessScratch::analyze`].
#[derive(Default)]
pub(crate) struct LivenessScratch {
    uses: RegSetTable,
    defs: Vec<InstrDef>,
    live_in: RegSetTable,
    live_out: RegSetTable,
    call_roots: RegSetTable,
    buf: Vec<u64>,
}

impl LivenessScratch {
    /// Computes backward register liveness (`live_out`) and/or runtime-call GC
    /// root sets (`call_roots`) for `proto`, sharing the backward liveness pass
    /// and reusing scratch allocations across functions and compilations.
    ///
    /// Returns `(call_roots, live_out)`. When `need_live_out` is `false`,
    /// `live_out` is empty (`stride == 0`), so [`RegSetTable::contains_or_unknown`]
    /// conservatively returns `true`.
    pub(crate) fn analyze(
        &mut self,
        proto: &FunctionProto,
        constants: &[ConstValue],
        need_call_roots: bool,
        need_live_out: bool,
    ) -> (Option<&RegSetTable>, &RegSetTable) {
        if !need_call_roots && !need_live_out {
            self.live_out.reset_zeroed(0, 0);
            return (None, &self.live_out);
        }

        let code = &proto.code;
        let num_regs = proto.num_regs as usize;
        let stride = num_regs.div_ceil(64);
        self.uses.reset_zeroed(code.len(), stride);
        self.defs.clear();
        self.defs.reserve(code.len());
        let mut has_backward_jump = false;
        for (pc, &instr) in code.iter().enumerate() {
            self.defs.push(uses_and_def(instr, self.uses.row_mut(pc)));
            if crate::codegen::instr_jump_target(instr).is_some_and(|target| target as usize <= pc)
            {
                has_backward_jump = true;
            }
        }

        self.live_in.reset_zeroed(code.len(), stride);
        self.live_out.reset_zeroed(code.len(), stride);
        self.buf.clear();
        self.buf.resize(stride * 2, 0);
        let (entry, scratch) = self.buf.split_at_mut(stride);

        let mut changed = true;
        while changed {
            changed = false;
            for pc in (0..code.len()).rev() {
                let out = self.live_out.row_mut(pc);
                out.fill(0);
                for succ in successors(code, pc).into_iter().flatten() {
                    if succ < code.len() {
                        slice_union_with(out, self.live_in.row(succ));
                    }
                }
                scratch.copy_from_slice(out);
                if let InstrDef::Reg(r) = self.defs[pc] {
                    slice_set(scratch, r, false);
                }
                slice_union_with(scratch, self.uses.row(pc));
                if slice_copy_from(self.live_in.row_mut(pc), scratch) {
                    changed = true;
                }
            }
            if !has_backward_jump {
                break;
            }
        }

        if !need_call_roots {
            return (None, &self.live_out);
        }

        // Start with registers live after the instruction (excluding the
        // register overwritten by the instruction itself) plus registers read
        // by the instruction, except `Add`/`AddIntImm` whose cold slow path
        // roots its own object operands.
        // Keep `self.live_out` intact when `need_live_out` is true by working in `self.call_roots`.
        self.call_roots.words.clear();
        self.call_roots
            .words
            .extend_from_slice(&self.live_out.words);
        self.call_roots.stride = stride;
        for (pc, &instr) in code.iter().enumerate() {
            if let InstrDef::Reg(r) = self.defs[pc] {
                slice_set(self.call_roots.row_mut(pc), r, false);
            }
            if !matches!(instr, Instr::Add { .. } | Instr::AddIntImm { .. }) {
                slice_union_with(self.call_roots.row_mut(pc), self.uses.row(pc));
            }
        }

        // Exclude registers known to hold a number, boolean, `undefined`, or `null`.
        // Registers other than the parameters start as `undefined`.
        for r in proto.arity..proto.num_regs {
            slice_insert(entry, r);
        }
        forward_must_into(
            code,
            has_backward_jump,
            &mut self.live_in,
            entry,
            scratch,
            |pc, instr, known| {
                transfer_non_heap(instr, self.defs[pc], constants, known);
            },
        );
        for (out_w, &nh_w) in self.call_roots.words.iter_mut().zip(&self.live_in.words) {
            *out_w &= !nh_w;
        }

        // Exclude registers known to still hold an unchanged argument or `this`.
        if proto.arity > 0 || code.iter().any(|i| matches!(i, Instr::LoadThis { .. })) {
            entry.fill(0);
            for r in 0..proto.arity.min(proto.num_regs) {
                slice_insert(entry, r);
            }
            forward_must_into(
                code,
                has_backward_jump,
                &mut self.live_in,
                entry,
                scratch,
                |pc, instr, caller_rooted| {
                    transfer_caller_rooted(instr, self.defs[pc], caller_rooted);
                },
            );
            for (out_w, &arg_w) in self.call_roots.words.iter_mut().zip(&self.live_in.words) {
                *out_w &= !arg_w;
            }
        }

        // `DefineOwnProp` on a known non-exotic target (`NewObject`, `NewArray`,
        // or `MakeClosure`) never runs JS or triggers GC, so it needs no root spills.
        if code
            .iter()
            .any(|i| matches!(i, Instr::DefineOwnProp { .. }))
        {
            entry.fill(0);
            forward_must_into(
                code,
                has_backward_jump,
                &mut self.live_in,
                entry,
                scratch,
                |pc, instr, known| {
                    transfer_non_exotic(instr, self.defs[pc], known);
                },
            );
            for (pc, &instr) in code.iter().enumerate() {
                if let Instr::DefineOwnProp { obj, .. } = instr
                    && slice_contains(self.live_in.row(pc), obj)
                {
                    self.call_roots.row_mut(pc).fill(0);
                }
            }
        }

        if !need_live_out {
            self.live_out.reset_zeroed(0, 0);
        }

        (Some(&self.call_roots), &self.live_out)
    }
}

#[cfg(test)]
mod tests {
    use sje_compiler::compile_source;

    use super::*;

    fn row_regs(table: &RegSetTable, pc: usize, num_regs: usize) -> Vec<usize> {
        table.iter_row(pc, num_regs).collect()
    }

    fn reachable_pcs(code: &[Instr]) -> Vec<bool> {
        let mut seen = vec![false; code.len()];
        if code.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(pc) = stack.pop() {
            for succ in successors(code, pc).into_iter().flatten() {
                if succ < code.len() && !seen[succ] {
                    seen[succ] = true;
                    stack.push(succ);
                }
            }
        }
        seen
    }

    fn reference_analyze(
        proto: &FunctionProto,
        constants: &[ConstValue],
    ) -> (RegSetTable, RegSetTable) {
        let code = &proto.code;
        let num_regs = proto.num_regs as usize;
        let stride = num_regs.div_ceil(64);
        let mut uses = RegSetTable::default();
        uses.reset_zeroed(code.len(), stride);
        let defs: Vec<InstrDef> = code
            .iter()
            .enumerate()
            .map(|(pc, &instr)| uses_and_def(instr, uses.row_mut(pc)))
            .collect();

        let mut live_in = RegSetTable::default();
        let mut live_out = RegSetTable::default();
        live_in.reset_zeroed(code.len(), stride);
        live_out.reset_zeroed(code.len(), stride);
        let mut scratch = vec![0u64; stride];

        let mut changed = true;
        while changed {
            changed = false;
            for pc in (0..code.len()).rev() {
                let out = live_out.row_mut(pc);
                out.fill(0);
                for succ in successors(code, pc).into_iter().flatten() {
                    if succ < code.len() {
                        slice_union_with(out, live_in.row(succ));
                    }
                }
                scratch.copy_from_slice(out);
                if let InstrDef::Reg(r) = defs[pc] {
                    slice_set(&mut scratch, r, false);
                }
                slice_union_with(&mut scratch, uses.row(pc));
                if slice_copy_from(live_in.row_mut(pc), &scratch) {
                    changed = true;
                }
            }
        }

        let mut call_roots = RegSetTable {
            words: live_out.words.clone(),
            stride,
        };
        for (pc, &instr) in code.iter().enumerate() {
            if let InstrDef::Reg(r) = defs[pc] {
                slice_set(call_roots.row_mut(pc), r, false);
            }
            if !matches!(instr, Instr::Add { .. } | Instr::AddIntImm { .. }) {
                slice_union_with(call_roots.row_mut(pc), uses.row(pc));
            }
        }

        let mut entry = vec![0u64; stride];
        for r in proto.arity..proto.num_regs {
            slice_insert(&mut entry, r);
        }
        forward_must_into(
            code,
            true,
            &mut live_in,
            &entry,
            &mut scratch,
            |pc, instr, known| transfer_non_heap(instr, defs[pc], constants, known),
        );
        for (out_w, &nh_w) in call_roots.words.iter_mut().zip(&live_in.words) {
            *out_w &= !nh_w;
        }

        entry.fill(0);
        for r in 0..proto.arity.min(proto.num_regs) {
            slice_insert(&mut entry, r);
        }
        forward_must_into(
            code,
            true,
            &mut live_in,
            &entry,
            &mut scratch,
            |pc, instr, args| transfer_caller_rooted(instr, defs[pc], args),
        );
        for (out_w, &arg_w) in call_roots.words.iter_mut().zip(&live_in.words) {
            *out_w &= !arg_w;
        }

        entry.fill(0);
        forward_must_into(
            code,
            true,
            &mut live_in,
            &entry,
            &mut scratch,
            |pc, instr, known| transfer_non_exotic(instr, defs[pc], known),
        );
        for (pc, &instr) in code.iter().enumerate() {
            if let Instr::DefineOwnProp { obj, .. } = instr
                && slice_contains(live_in.row(pc), obj)
            {
                call_roots.row_mut(pc).fill(0);
            }
        }

        (call_roots, live_out)
    }

    fn assert_proto_parity(proto: &FunctionProto, constants: &[ConstValue]) {
        let (ref_roots, ref_live_out) = reference_analyze(proto, constants);
        let reachable = reachable_pcs(&proto.code);
        let num_regs = proto.num_regs as usize;
        let mut scratch = LivenessScratch::default();

        let (got_roots, got_live_out) = scratch.analyze(proto, constants, true, true);
        let got_roots = got_roots.unwrap();
        for (pc, &is_reach) in reachable.iter().enumerate() {
            if is_reach {
                assert_eq!(
                    row_regs(got_live_out, pc, num_regs),
                    row_regs(&ref_live_out, pc, num_regs)
                );
                assert_eq!(
                    row_regs(got_roots, pc, num_regs),
                    row_regs(&ref_roots, pc, num_regs)
                );
            }
        }
    }

    fn assert_source_liveness_parity(src: &str) {
        let module = compile_source(src, "liveness.js").unwrap();
        for proto in &module.functions {
            assert_proto_parity(proto, &module.constants);
        }
    }

    fn pc0_loop_proto() -> FunctionProto {
        FunctionProto {
            name_str: 0,
            arity: 1,
            length: 1,
            has_rest: false,
            is_arrow: false,
            is_generator: false,
            is_async: false,
            is_method: false,
            is_class_constructor: false,
            uses_arguments: false,
            mapped_arguments: false,
            strict: false,
            num_regs: 2,
            num_local_cells: 0,
            captured_params: Vec::new(),
            upvalues: Vec::new(),
            ic_count: 0,
            handlers: Vec::new(),
            return_handlers: Vec::new(),
            source: Default::default(),
            code: vec![
                Instr::AddIntImm {
                    dst: 0,
                    lhs: 0,
                    imm: 1,
                },
                Instr::LtIntImmJumpFalse {
                    lhs: 0,
                    imm: 5,
                    target: 3,
                },
                Instr::Jump { target: 0 },
                Instr::Return { val: 0 },
            ],
        }
    }

    #[test]
    fn liveness_loop_free_and_looping_parity() {
        assert_source_liveness_parity("const a = { x: 1 }; const b = [a.x + 2]; b[0];");

        assert_source_liveness_parity(
            "function pick(a, b, c) { let r = a; if (c) { r = { v: b }; } else { r = b; } return r; }\npick(1, 2, true);",
        );

        assert_source_liveness_parity(
            "function sum(n) { let acc = 0; const box = { v: 1 }; for (let i = 0; i < n; i++) { acc = acc + box.v; } return acc; }\nsum(4);",
        );

        assert_source_liveness_parity(
            "function doLoop(a) { let x = a; do { x = x + 1; } while (x < 5); return x; }\ndoLoop(1);",
        );

        assert_source_liveness_parity(
            "function zeroArityLoop() { let x = { v: 0 }; for (let i = 0; i < 3; i++) { x = { v: x.v + 1 }; } return x.v; }\nzeroArityLoop();",
        );

        assert_source_liveness_parity(
            "function counter() { let count = 0; return function next() { count += 1; return count; }; }\ncounter()();",
        );

        let proto = pc0_loop_proto();
        assert_proto_parity(&proto, &[]);
    }
}
