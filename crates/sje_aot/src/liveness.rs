//! Register analyses of native-eligible functions that choose which registers
//! a runtime call must root: the registers that the call reads or that are
//! live after it, except the registers that cannot hold a heap reference and
//! the registers that still hold an argument, which the caller roots.

use sje_compiler::{ConstValue, FunctionProto, Instr};

/// Flat table of fixed-size register bit sets, one row per bytecode instruction.
pub(crate) struct RegSetTable {
    words: Vec<u64>,
    stride: usize,
}

impl RegSetTable {
    pub(crate) fn empty() -> Self {
        Self {
            words: Vec::new(),
            stride: 0,
        }
    }

    fn zeroed(rows: usize, stride: usize) -> Self {
        Self {
            words: vec![0; rows * stride],
            stride,
        }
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
        | Instr::NewObject { dst, .. }
        | Instr::MakeClosure { dst, .. } => InstrDef::Reg(dst),
        Instr::Move { dst, src }
        | Instr::Neg { dst, src }
        | Instr::BitNot { dst, src }
        | Instr::ToNumber { dst, src }
        | Instr::ToString { dst, src }
        | Instr::Not { dst, src }
        | Instr::TypeOf { dst, src }
        | Instr::AddIntImm { dst, lhs: src, .. }
        | Instr::SubIntImm { dst, lhs: src, .. }
        | Instr::GetProp { dst, obj: src, .. }
        | Instr::ObjectKeys { dst, obj: src } => {
            slice_insert(uses, src);
            InstrDef::Reg(dst)
        }
        Instr::SetGlobal { src, .. } => {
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
        Instr::Jump { .. } | Instr::Nop => InstrDef::None,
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
        Instr::DefineAccessor { obj, key, func, .. } => {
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
        | Instr::InstanceOf { dst, .. } => slice_set(known, dst, true),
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
        | Instr::ToNumber { dst, src } => {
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

/// Updates `args`, the registers known to hold an unchanged argument, for the
/// effect of `instr`.
fn transfer_args(instr: Instr, def: InstrDef, args: &mut [u64]) {
    match instr {
        Instr::Move { dst, src } => {
            let value = slice_contains(args, src);
            slice_set(args, dst, value);
        }
        _ => match def {
            InstrDef::None => {}
            InstrDef::Reg(r) => slice_set(args, r, false),
            InstrDef::Unknown => args.fill(0),
        },
    }
}

/// Solves a forward "known on every path" analysis in place into `state_in`:
/// `entry` holds before the first instruction, and `transfer` applies the
/// effect of one instruction.
fn forward_must_into<F>(
    code: &[Instr],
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
    }
}

/// Result of register liveness and GC-root analysis for one native function.
pub(crate) struct FunctionLiveness {
    /// For each instruction, the registers that must be rooted during a runtime
    /// call it makes. Empty when `need_call_roots` is `false`.
    pub(crate) call_roots: RegSetTable,
    /// For each instruction, the registers live on exit from that instruction
    /// along any outgoing CFG edge. Empty when `need_live_out` is `false`.
    pub(crate) live_out: RegSetTable,
}

/// Computes backward register liveness (`live_out`) and/or runtime-call GC
/// root sets (`call_roots`) for `proto`, sharing the backward liveness pass.
pub(crate) fn analyze(
    proto: &FunctionProto,
    constants: &[ConstValue],
    need_call_roots: bool,
    need_live_out: bool,
) -> FunctionLiveness {
    if !need_call_roots && !need_live_out {
        return FunctionLiveness {
            call_roots: RegSetTable::empty(),
            live_out: RegSetTable::empty(),
        };
    }

    let code = &proto.code;
    let num_regs = proto.num_regs as usize;
    let stride = num_regs.div_ceil(64);
    let mut uses = RegSetTable::zeroed(code.len(), stride);
    let mut defs = Vec::with_capacity(code.len());
    for (pc, &instr) in code.iter().enumerate() {
        defs.push(uses_and_def(instr, uses.row_mut(pc)));
    }

    let mut live_in = RegSetTable::zeroed(code.len(), stride);
    let mut live_out = RegSetTable::zeroed(code.len(), stride);
    let mut buf = vec![0u64; stride * 2];
    let (entry, scratch) = buf.split_at_mut(stride);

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
                slice_set(scratch, r, false);
            }
            slice_union_with(scratch, uses.row(pc));
            if slice_copy_from(live_in.row_mut(pc), scratch) {
                changed = true;
            }
        }
    }

    if !need_call_roots {
        return FunctionLiveness {
            call_roots: RegSetTable::empty(),
            live_out,
        };
    }

    let (mut call_roots, saved_live_out) = if need_live_out {
        let copy = RegSetTable {
            words: live_out.words.clone(),
            stride,
        };
        (copy, live_out)
    } else {
        (live_out, RegSetTable::empty())
    };

    // Start with registers read by the instruction or live after it.
    slice_union_with(&mut call_roots.words, &uses.words);

    // Exclude registers known to hold a number, boolean, `undefined`, or `null`.
    // Registers other than the parameters start as `undefined`.
    for r in proto.arity..proto.num_regs {
        slice_insert(entry, r);
    }
    forward_must_into(code, &mut live_in, entry, scratch, |pc, instr, known| {
        transfer_non_heap(instr, defs[pc], constants, known);
    });
    for (out_w, &nh_w) in call_roots.words.iter_mut().zip(&live_in.words) {
        *out_w &= !nh_w;
    }

    // Exclude registers known to still hold an unchanged argument.
    entry.fill(0);
    for r in 0..proto.arity.min(proto.num_regs) {
        slice_insert(entry, r);
    }
    forward_must_into(code, &mut live_in, entry, scratch, |pc, instr, args| {
        transfer_args(instr, defs[pc], args);
    });
    for (out_w, &arg_w) in call_roots.words.iter_mut().zip(&live_in.words) {
        *out_w &= !arg_w;
    }

    FunctionLiveness {
        call_roots,
        live_out: saved_live_out,
    }
}
