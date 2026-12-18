//! Register analyses of native-eligible functions that choose which registers
//! a runtime call must root: the registers that the call reads or that are
//! live after it, except the registers that cannot hold a heap reference and
//! the registers that still hold an argument, which the caller roots.

use sje_compiler::{FunctionProto, Instr};

/// Fixed-size register bit set.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct RegSet {
    words: Vec<u64>,
}

impl RegSet {
    fn new(num_regs: usize) -> Self {
        Self {
            words: vec![0; num_regs.div_ceil(64)],
        }
    }

    fn insert(&mut self, reg: u16) {
        let reg = reg as usize;
        if let Some(word) = self.words.get_mut(reg / 64) {
            *word |= 1 << (reg % 64);
        }
    }

    fn contains(&self, reg: u16) -> bool {
        let reg = reg as usize;
        self.words
            .get(reg / 64)
            .is_some_and(|word| word & (1 << (reg % 64)) != 0)
    }

    fn set(&mut self, reg: u16, value: bool) {
        let reg = reg as usize;
        if let Some(word) = self.words.get_mut(reg / 64) {
            if value {
                *word |= 1 << (reg % 64);
            } else {
                *word &= !(1 << (reg % 64));
            }
        }
    }

    fn insert_all(&mut self) {
        self.words.fill(u64::MAX);
    }

    fn difference_with(&mut self, other: &RegSet) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a &= !*b;
        }
    }

    fn intersect_with(&mut self, other: &RegSet) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a &= *b;
        }
    }

    fn union_with(&mut self, other: &RegSet) {
        for (a, b) in self.words.iter_mut().zip(&other.words) {
            *a |= *b;
        }
    }

    /// Iterates the registers in the set below `num_regs`, in ascending order.
    pub(crate) fn iter(&self, num_regs: usize) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(move |(w, &word)| {
            (0..64)
                .filter(move |bit| word & (1 << bit) != 0)
                .map(move |bit| w * 64 + bit)
                .filter(move |&reg| reg < num_regs)
        })
    }
}

/// Adds the registers that instruction `instr` reads and writes to `uses` and
/// `defs`.
///
/// Returns `false` for an instruction that native code never lowers. Such an
/// instruction reads every register, which keeps the analyses conservative.
fn uses_and_defs(instr: Instr, uses: &mut RegSet, defs: &mut RegSet) -> bool {
    let range = |set: &mut RegSet, start: u16, count: u16| {
        for r in start..start.saturating_add(count) {
            set.insert(r);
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
        | Instr::MakeClosure { dst, .. } => defs.insert(dst),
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
            uses.insert(src);
            defs.insert(dst);
        }
        Instr::SetGlobal { src, .. } => uses.insert(src),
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
            uses.insert(lhs);
            uses.insert(rhs);
            defs.insert(dst);
        }
        Instr::Inc { reg } | Instr::Dec { reg } => {
            uses.insert(reg);
            defs.insert(reg);
        }
        Instr::Jump { .. } | Instr::Nop => {}
        Instr::JumpIfFalse { cond: reg, .. }
        | Instr::JumpIfTrue { cond: reg, .. }
        | Instr::JumpIfNullish { val: reg, .. }
        | Instr::JumpIfNotNullish { val: reg, .. }
        | Instr::LtIntImmJumpFalse { lhs: reg, .. }
        | Instr::Return { val: reg }
        | Instr::Throw { val: reg } => uses.insert(reg),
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
            uses.insert(lhs);
            uses.insert(rhs);
        }
        Instr::SetElem { obj, key, val } | Instr::DefineDataProp { obj, key, val } => {
            uses.insert(obj);
            uses.insert(key);
            uses.insert(val);
        }
        Instr::DefineAccessor { obj, key, func, .. } => {
            uses.insert(obj);
            uses.insert(key);
            uses.insert(func);
        }
        Instr::NewArray { dst, start, count } => {
            range(uses, start, count);
            defs.insert(dst);
        }
        Instr::CallKnown {
            dst,
            args_start,
            argc,
            ..
        } => {
            range(uses, args_start, argc);
            defs.insert(dst);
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
            uses.insert(callee);
            range(uses, args_start, argc);
            defs.insert(dst);
        }
        Instr::CallSpread {
            dst,
            callee,
            this_reg,
            args_arr,
        } => {
            uses.insert(callee);
            uses.insert(this_reg);
            uses.insert(args_arr);
            defs.insert(dst);
        }
        _ => {
            uses.insert_all();
            return false;
        }
    }
    true
}

/// Successor program counters of the instruction at `pc`.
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
fn transfer_non_heap(instr: Instr, known: &mut RegSet) {
    let numeric = |known: &RegSet, a: u16, b: u16| known.contains(a) || known.contains(b);
    match instr {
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
        | Instr::InstanceOf { dst, .. } => known.set(dst, true),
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
            known.set(dst, value);
        }
        // `+` concatenates when an operand converts to a string.
        Instr::Add { dst, lhs, rhs } => {
            let value = known.contains(lhs) && known.contains(rhs);
            known.set(dst, value);
        }
        Instr::Move { dst, src }
        | Instr::AddIntImm { dst, lhs: src, .. }
        | Instr::Neg { dst, src }
        | Instr::BitNot { dst, src }
        | Instr::ToNumber { dst, src } => {
            let value = known.contains(src);
            known.set(dst, value);
        }
        // `++` and `--` keep a Number a Number.
        Instr::Inc { .. } | Instr::Dec { .. } => {}
        _ => {
            let mut uses = RegSet::new(0);
            let mut defs = RegSet::new(known.words.len() * 64);
            if uses_and_defs(instr, &mut uses, &mut defs) {
                known.difference_with(&defs);
            } else {
                known.words.fill(0);
            }
        }
    }
}

/// Updates `args`, the registers known to hold an unchanged argument, for the
/// effect of `instr`.
fn transfer_args(instr: Instr, args: &mut RegSet) {
    match instr {
        Instr::Move { dst, src } => {
            let value = args.contains(src);
            args.set(dst, value);
        }
        _ => {
            let mut uses = RegSet::new(0);
            let mut defs = RegSet::new(args.words.len() * 64);
            if uses_and_defs(instr, &mut uses, &mut defs) {
                args.difference_with(&defs);
            } else {
                args.words.fill(0);
            }
        }
    }
}

/// Solves a forward "known on every path" analysis: `entry` holds before the
/// first instruction, and `transfer` applies the effect of one instruction.
/// Returns the facts that hold before each instruction.
fn forward_must(
    proto: &FunctionProto,
    entry: RegSet,
    transfer: fn(Instr, &mut RegSet),
) -> Vec<RegSet> {
    let code = &proto.code;
    let mut all = RegSet::new(proto.num_regs as usize);
    all.insert_all();
    let mut state_in = vec![all; code.len()];
    if code.is_empty() {
        return state_in;
    }
    state_in[0] = entry;

    let mut changed = true;
    while changed {
        changed = false;
        for pc in 0..code.len() {
            let mut out = state_in[pc].clone();
            transfer(code[pc], &mut out);
            for succ in successors(code, pc).into_iter().flatten() {
                if let Some(next) = state_in.get_mut(succ) {
                    let before = next.clone();
                    next.intersect_with(&out);
                    if *next != before {
                        changed = true;
                    }
                }
            }
        }
    }
    state_in
}

/// For each instruction, the registers that need no root before it runs.
///
/// A register needs no root when it holds a number, boolean, `undefined`, or
/// `null`, or when it still holds an argument. Native functions run only as the
/// module entry, which has no parameters, or through a direct call from another
/// native function. That caller roots the arguments before the call and does
/// not change its root frame until the call returns.
fn rootless_regs(proto: &FunctionProto) -> Vec<RegSet> {
    let num_regs = proto.num_regs as usize;
    // Registers other than the parameters start as `undefined`.
    let mut undefined = RegSet::new(num_regs);
    for r in proto.arity..proto.num_regs {
        undefined.insert(r);
    }
    let mut params = RegSet::new(num_regs);
    for r in 0..proto.arity.min(proto.num_regs) {
        params.insert(r);
    }
    let mut rootless = forward_must(proto, undefined, transfer_non_heap);
    let args = forward_must(proto, params, transfer_args);
    for (set, args) in rootless.iter_mut().zip(&args) {
        set.union_with(args);
    }
    rootless
}

/// For each instruction, the registers that must be rooted during a runtime
/// call it makes: the registers it reads and the registers live after it,
/// except the registers that need no root (see [`rootless_regs`]).
pub(crate) fn call_roots(proto: &FunctionProto) -> Vec<RegSet> {
    let code = &proto.code;
    let num_regs = proto.num_regs as usize;
    let mut uses = Vec::with_capacity(code.len());
    let mut defs = Vec::with_capacity(code.len());
    for &instr in code {
        let mut u = RegSet::new(num_regs);
        let mut d = RegSet::new(num_regs);
        uses_and_defs(instr, &mut u, &mut d);
        uses.push(u);
        defs.push(d);
    }

    let empty = RegSet::new(num_regs);
    let mut live_in = vec![empty.clone(); code.len()];
    let mut live_out = vec![empty; code.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for pc in (0..code.len()).rev() {
            let mut out = RegSet::new(num_regs);
            for succ in successors(code, pc).into_iter().flatten() {
                if let Some(set) = live_in.get(succ) {
                    out.union_with(set);
                }
            }
            let mut inn = out.clone();
            inn.difference_with(&defs[pc]);
            inn.union_with(&uses[pc]);
            if inn != live_in[pc] {
                live_in[pc] = inn;
                changed = true;
            }
            live_out[pc] = out;
        }
    }

    let rootless = rootless_regs(proto);
    for ((out, u), known) in live_out.iter_mut().zip(&uses).zip(&rootless) {
        out.union_with(u);
        out.difference_with(known);
    }
    live_out
}
