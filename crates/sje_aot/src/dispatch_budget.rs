//! Native stack and GC-poll budgets of native calls.

use cranelift_module::FuncId as ClFuncId;
use sje_aot_rt::{
    MAX_DIRECT_ARITY, MAX_HELPER_UNPOLLED_ALLOC_OPS, MAX_NATIVE_STACK_BYTES, NativeFnEntry,
};
use sje_compiler::{CompiledModule, FunctionProto, Instr};

use crate::codegen::{
    MAX_I32_DEPTH, estimate_native_frame_bytes, has_backward_jump, is_pure_int_body,
};

#[derive(Clone, Copy)]
enum DispatchState {
    Unvisited,
    Visiting,
    Done(Option<CallBudget>),
}

#[derive(Clone, Copy)]
pub(crate) struct CallBudget {
    stack_bytes: u32,
    alloc_ops: u32,
}

impl CallBudget {
    pub fn poll_calls(self) -> bool {
        self.alloc_ops > MAX_HELPER_UNPOLLED_ALLOC_OPS
    }
}

fn may_allocate_without_gc_poll(instr: Instr) -> bool {
    !matches!(
        instr,
        Instr::LoadConst { .. }
            | Instr::LoadInt { .. }
            | Instr::LoadUndef { .. }
            | Instr::LoadNull { .. }
            | Instr::LoadTrue { .. }
            | Instr::LoadFalse { .. }
            | Instr::LoadThis { .. }
            | Instr::Move { .. }
            | Instr::Not { .. }
            | Instr::StrictEq { .. }
            | Instr::StrictNe { .. }
            | Instr::Eq { .. }
            | Instr::Ne { .. }
            | Instr::Lt { .. }
            | Instr::Le { .. }
            | Instr::Gt { .. }
            | Instr::Ge { .. }
            | Instr::Jump { .. }
            | Instr::JumpIfFalse { .. }
            | Instr::JumpIfTrue { .. }
            | Instr::JumpIfNullish { .. }
            | Instr::JumpIfNotNullish { .. }
            | Instr::LtJumpFalse { .. }
            | Instr::LeJumpFalse { .. }
            | Instr::LtIntImmJumpFalse { .. }
            | Instr::Return { .. }
            | Instr::Throw { .. }
            | Instr::Nop
            | Instr::CoerceThis
            | Instr::SetGlobal { .. }
            | Instr::InitGlobal { .. }
            | Instr::GetUpval { .. }
            | Instr::SetUpval { .. }
            | Instr::SetProto { .. }
            | Instr::ArrayPush { .. }
            | Instr::Call { .. }
            | Instr::DirectEval { .. }
            | Instr::CallMethod { .. }
            | Instr::Construct { .. }
            | Instr::ConstructSpread { .. }
            | Instr::CallSpread { .. }
            | Instr::CallKnown { .. }
    )
}

fn count_unpolled_alloc_ops(proto: &FunctionProto) -> u32 {
    proto
        .code
        .iter()
        .filter(|&&instr| may_allocate_without_gc_poll(instr))
        .count() as u32
}

/// Helper dispatch requires a loop-free tree with bounded allocations. Direct
/// calls can poll on loop back edges and between calls in a large tree. Keep
/// bounding each function's own straight-line work in both cases.
fn compute_dispatch_budget(
    module: &CompiledModule,
    has_native: &[bool],
    direct: bool,
) -> Vec<Option<CallBudget>> {
    debug_assert_eq!(module.functions.len(), has_native.len());
    let n = module.functions.len();
    let own_bytes: Vec<u32> = module
        .functions
        .iter()
        .map(estimate_native_frame_bytes)
        .collect();
    let own_allocs: Vec<u32> = module
        .functions
        .iter()
        .map(count_unpolled_alloc_ops)
        .collect();
    let eligible_self = |idx: usize| -> bool {
        has_native[idx]
            && own_bytes[idx] <= MAX_NATIVE_STACK_BYTES
            && own_allocs[idx] <= MAX_HELPER_UNPOLLED_ALLOC_OPS
            && (direct || !has_backward_jump(&module.functions[idx]))
    };
    let exceeds_budget = |idx: usize, bytes, allocs| {
        own_bytes[idx].saturating_add(bytes) > MAX_NATIVE_STACK_BYTES
            || (!direct && own_allocs[idx].saturating_add(allocs) > MAX_HELPER_UNPOLLED_ALLOC_OPS)
    };
    let mut state = vec![DispatchState::Unvisited; n];
    let mut stack: Vec<(usize, usize, u32, u32, bool)> = Vec::new();

    for start in 0..n {
        if !matches!(state[start], DispatchState::Unvisited) {
            continue;
        }
        if !eligible_self(start) {
            state[start] = DispatchState::Done(None);
            continue;
        }
        state[start] = DispatchState::Visiting;
        stack.push((start, 0, 0, 0, false));

        while let Some((u, pc, max_callee_bytes, sum_callee_allocs, unsafe_path)) = stack.pop() {
            if unsafe_path {
                state[u] = DispatchState::Done(None);
                if let Some(parent) = stack.last_mut() {
                    parent.4 = true;
                }
                continue;
            }

            let code = &module.functions[u].code;
            let mut idx = pc;
            let mut paused = false;
            let mut cur_max_bytes = max_callee_bytes;
            let mut cur_sum_allocs = sum_callee_allocs;
            let mut cur_unsafe = false;

            while idx < code.len() {
                let instr = code[idx];
                idx += 1;
                let Instr::CallKnown { proto_id, argc, .. } = instr else {
                    continue;
                };
                let v = proto_id as usize;
                if v >= n
                    || !has_native[v]
                    || argc > module.functions[v].arity
                    || !module.functions[v].upvalues.is_empty()
                {
                    continue;
                }
                // The unboxed integer twin checks its remaining depth and
                // cannot call anything except itself. Charge its whole stack
                // here, including the wrapper, and keep helper dispatch off.
                if direct && v == u && is_pure_int_body(proto_id, &module.functions[u]) {
                    cur_max_bytes = own_bytes[u].saturating_mul(MAX_I32_DEPTH);
                    break;
                }
                match state[v] {
                    DispatchState::Visiting | DispatchState::Done(None) => {
                        cur_unsafe = true;
                        break;
                    }
                    DispatchState::Done(Some(callee)) => {
                        cur_max_bytes = cur_max_bytes.max(callee.stack_bytes);
                        cur_sum_allocs = cur_sum_allocs.saturating_add(callee.alloc_ops);
                        if exceeds_budget(u, cur_max_bytes, cur_sum_allocs) {
                            cur_unsafe = true;
                            break;
                        }
                    }
                    DispatchState::Unvisited => {
                        if !eligible_self(v) {
                            state[v] = DispatchState::Done(None);
                            cur_unsafe = true;
                            break;
                        }
                        stack.push((u, idx, cur_max_bytes, cur_sum_allocs, false));
                        state[v] = DispatchState::Visiting;
                        stack.push((v, 0, 0, 0, false));
                        paused = true;
                        break;
                    }
                }
            }

            if paused {
                continue;
            }

            let res = if cur_unsafe || exceeds_budget(u, cur_max_bytes, cur_sum_allocs) {
                None
            } else {
                Some(CallBudget {
                    stack_bytes: own_bytes[u] + cur_max_bytes,
                    alloc_ops: own_allocs[u].saturating_add(cur_sum_allocs),
                })
            };
            state[u] = DispatchState::Done(res);
            if let Some(parent) = stack.last_mut() {
                match res {
                    None => parent.4 = true,
                    Some(callee) => {
                        parent.2 = parent.2.max(callee.stack_bytes);
                        parent.3 = parent.3.saturating_add(callee.alloc_ops);
                        if exceeds_budget(parent.0, parent.2, parent.3) {
                            parent.4 = true;
                        }
                    }
                }
            }
        }
    }

    state
        .into_iter()
        .map(|s| match s {
            DispatchState::Done(budget) => budget,
            _ => None,
        })
        .collect()
}

/// Direct calls spill roots at the call site, so compiled loops can poll
/// GC on back edges. Unbounded recursion and oversized call trees still need the VM.
pub(crate) fn plan_direct_call_budgets(
    module: &CompiledModule,
    has_native: &[bool],
) -> Vec<Option<CallBudget>> {
    compute_dispatch_budget(module, has_native, true)
}

/// Returns `true` when compiled code for `proto` can never re-enter another
/// native function directly (`CallKnown`) or through runtime dispatch helpers
/// (`Call*`, `Construct*`, `DirectEval`).
fn is_native_leaf(proto: &FunctionProto) -> bool {
    !proto.code.iter().any(|instr| {
        matches!(
            instr,
            Instr::Call { .. }
                | Instr::CallMethod { .. }
                | Instr::CallKnown { .. }
                | Instr::CallSpread { .. }
                | Instr::Construct { .. }
                | Instr::ConstructSpread { .. }
                | Instr::DirectEval { .. }
        )
    })
}

/// Entry of the native function table of a module, before the code has an
/// address.
#[derive(Clone, Copy)]
pub(crate) struct NativeFnPlan {
    /// Function that helper dispatch can call directly, with the native stack
    /// bytes that the call can use, or `None` when calls must go to the VM.
    pub direct: Option<(ClFuncId, u32)>,
    /// Declared fixed parameter count of the function.
    pub arity: u16,
    /// Whether the function captures upvalues and takes a trailing `*const u32`
    /// upvalue ID table pointer.
    pub has_upvalues: bool,
    /// Whether the function is a native-stack leaf that cannot re-enter any
    /// compiled native function.
    pub is_native_leaf: bool,
}

impl NativeFnPlan {
    /// Packs the entry flags into the `NativeFnEntry::has_upvalues` byte.
    pub fn flags(self) -> u8 {
        let mut flags = 0u8;
        if self.has_upvalues {
            flags |= NativeFnEntry::HAS_UPVALUES_FLAG;
        }
        if self.direct.is_some() && self.is_native_leaf {
            flags |= NativeFnEntry::NATIVE_LEAF_FLAG;
        }
        flags
    }
}

/// Plans the native function table of `module`, which helper dispatch reads
/// to call compiled functions directly.
pub(crate) fn plan_native_fns(
    module: &CompiledModule,
    fn_ids: &[Option<ClFuncId>],
    has_native: &[bool],
) -> Vec<NativeFnPlan> {
    let budgets = compute_dispatch_budget(module, has_native, false);
    fn_ids
        .iter()
        .zip(&budgets)
        .zip(&module.functions)
        .map(|((id, budget), proto)| NativeFnPlan {
            direct: match (*id, *budget) {
                (Some(fid), Some(budget)) if proto.arity <= MAX_DIRECT_ARITY => {
                    Some((fid, budget.stack_bytes))
                }
                _ => None,
            },
            arity: proto.arity,
            has_upvalues: !proto.upvalues.is_empty(),
            is_native_leaf: is_native_leaf(proto),
        })
        .collect()
}
