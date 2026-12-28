//! Register liveness checks shared by the IR optimizer and VM lowering.

use smallvec::SmallVec;

use crate::{FunctionProto, Instr};

/// Reusable generation-stamped scratch buffer for conservative dead-register
/// queries during instruction fusion.
#[derive(Default)]
pub struct DeadRegQuery {
    visited_gen: Vec<u32>,
    gen_id: u32,
    stack: SmallVec<[usize; 32]>,
}

const MAX_DEAD_REG_STEPS: usize = 512;
/// Number of 64-bit words in the stack-allocated visited bitset.
/// Covers functions up to 320 instructions without heap allocation.
const STACK_VISITED_WORDS: usize = 5;
const STACK_VISITED_LEN: usize = STACK_VISITED_WORDS * 64;

impl DeadRegQuery {
    #[inline]
    pub fn is_reg_dead_at(&mut self, func: &FunctionProto, reg: u16, start: usize) -> bool {
        self.is_reg_dead_from(func, reg, start, func.code.len())
    }

    /// Conservatively verifies that `reg` is never read along any control-flow path
    /// (including exception and generator return handlers) reachable from `start1`
    /// or `start2` before being definitely overwritten.
    pub fn is_reg_dead_from(
        &mut self,
        func: &FunctionProto,
        reg: u16,
        start1: usize,
        start2: usize,
    ) -> bool {
        let len = func.code.len();
        if len <= STACK_VISITED_LEN {
            let mut visited = [0u64; STACK_VISITED_WORDS];
            Self::dfs_dead_from(&mut self.stack, func, reg, start1, start2, |p| {
                let word = &mut visited[p >> 6];
                let mask = 1u64 << (p & 63);
                if (*word & mask) != 0 {
                    return false;
                }
                *word |= mask;
                true
            })
        } else {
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
            let visited_gen = &mut self.visited_gen;
            Self::dfs_dead_from(&mut self.stack, func, reg, start1, start2, |p| {
                if visited_gen[p] == gen_id {
                    return false;
                }
                visited_gen[p] = gen_id;
                true
            })
        }
    }

    #[inline(always)]
    fn dfs_dead_from(
        stack: &mut SmallVec<[usize; 32]>,
        func: &FunctionProto,
        reg: u16,
        start1: usize,
        start2: usize,
        mut mark_visited: impl FnMut(usize) -> bool,
    ) -> bool {
        let code = &func.code;
        let len = code.len();
        stack.clear();
        stack.push(start1);
        stack.push(start2);

        let mut steps = 0usize;
        while let Some(p) = stack.pop() {
            if p >= len || !mark_visited(p) {
                continue;
            }
            steps += 1;
            if steps > MAX_DEAD_REG_STEPS {
                return false;
            }

            let p_u32 = p as u32;
            for h in &func.handlers {
                if p_u32 >= h.try_start && p_u32 < h.try_end && h.catch_reg != reg {
                    stack.push(h.catch_pc as usize);
                }
            }
            for rh in &func.return_handlers {
                if p_u32 >= rh.try_start && p_u32 < rh.try_end && rh.ret_reg != reg {
                    stack.push(rh.handler_pc as usize);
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
                    stack.push(target as usize);
                }
                Instr::JumpIfFalse { target, .. }
                | Instr::JumpIfTrue { target, .. }
                | Instr::JumpIfNullish { target, .. }
                | Instr::JumpIfNotNullish { target, .. }
                | Instr::LtJumpFalse { target, .. }
                | Instr::LeJumpFalse { target, .. }
                | Instr::LtIntImmJumpFalse { target, .. } => {
                    stack.push(p + 1);
                    stack.push(target as usize);
                }
                _ => {
                    stack.push(p + 1);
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
        | Instr::NewRegExpUtf16 { .. }
        | Instr::ImportModule { .. }
        | Instr::LoadImportMeta { .. }
        | Instr::Nop => false,

        Instr::Move { src, .. }
        | Instr::CheckTdz { src, .. }
        | Instr::SetGlobal { src, .. }
        | Instr::InitGlobal { src, .. }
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
        | Instr::CloseDecoratorContext { ctx: src }
        | Instr::GetSuperElem { key: src, .. }
        | Instr::EnterWith { obj: src }
        | Instr::GetWithBinding { obj: src, .. }
        | Instr::Dispose { reg: src, .. }
        | Instr::Return { val: src }
        | Instr::Throw { val: src }
        | Instr::GetIterator { src, .. }
        | Instr::AddDisposable { src, .. }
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
        Instr::NewDecoratorContext { name, inits, .. } => reg == name || reg == inits,
        Instr::RunInitializers {
            list,
            this_reg,
            val,
            ..
        } => reg == list || reg == this_reg || reg == val,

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
        | Instr::NewDecoratorContext { dst, .. }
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
        | Instr::AddDisposable { dst, .. }
        | Instr::Yield { dst, .. }
        | Instr::Await { dst, .. }
        | Instr::NewRegExp { dst, .. }
        | Instr::NewRegExpUtf16 { dst, .. }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_proto(code: Vec<Instr>) -> FunctionProto {
        FunctionProto {
            name_str: 0,
            arity: 0,
            length: 0,
            has_rest: false,
            is_arrow: false,
            is_generator: false,
            is_async: false,
            is_method: false,
            is_class_constructor: false,
            uses_arguments: false,
            mapped_arguments: false,
            strict: false,
            num_regs: 8,
            num_local_cells: 0,
            captured_params: Vec::new(),
            upvalues: Vec::new(),
            ic_count: 0,
            handlers: Vec::new(),
            return_handlers: Vec::new(),
            source: Default::default(),
            code,
        }
    }

    fn loop_proto(len: usize, reads_reg: bool) -> FunctionProto {
        let mut code = vec![Instr::Nop; len];
        code[len - 2] = Instr::JumpIfTrue { cond: 0, target: 0 };
        code[len - 1] = Instr::Return {
            val: if reads_reg { 1 } else { 0 },
        };
        make_proto(code)
    }

    #[test]
    fn dead_reg_query_stack_and_heap_boundaries() {
        let mut query = DeadRegQuery::default();

        let exact_dead = loop_proto(STACK_VISITED_LEN, false);
        assert!(query.is_reg_dead_at(&exact_dead, 1, 0));

        let exact_live = loop_proto(STACK_VISITED_LEN, true);
        assert!(!query.is_reg_dead_at(&exact_live, 1, 0));

        let heap_dead = loop_proto(STACK_VISITED_LEN + 1, false);
        assert!(query.is_reg_dead_at(&heap_dead, 1, 0));

        let heap_live = loop_proto(STACK_VISITED_LEN + 1, true);
        assert!(!query.is_reg_dead_at(&heap_live, 1, 0));
    }
}
