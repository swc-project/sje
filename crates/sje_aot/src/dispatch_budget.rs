//! Native stack and GC-poll budgets of native calls.

use cranelift_module::FuncId as ClFuncId;
use sje_aot_rt::{MAX_DIRECT_ARITY, MAX_HELPER_UNPOLLED_ALLOC_OPS, MAX_NATIVE_STACK_BYTES};
use sje_compiler::{CompiledModule, FunctionProto, Instr};

use crate::codegen::{estimate_native_frame_bytes, has_backward_jump};

#[derive(Clone, Copy)]
enum HelperDispatchState {
    Unvisited,
    Visiting,
    Done(Option<(u32, u32)>),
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

/// Computes the conservative maximum native stack bytes required by each
/// compiled function for native dispatch, returning `None` when a
/// function is not compiled, can reach a loop through helper dispatch, can reach a
/// direct native recursion cycle, exceeds `MAX_NATIVE_STACK_BYTES`, or can
/// execute more than `MAX_HELPER_UNPOLLED_ALLOC_OPS` allocation-capable
/// instructions without polling GC.
fn compute_dispatch_budget(
    module: &CompiledModule,
    fn_ids: &[Option<ClFuncId>],
    allow_loops: bool,
) -> Vec<Option<u32>> {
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
        fn_ids[idx].is_some()
            && own_bytes[idx] <= MAX_NATIVE_STACK_BYTES
            && own_allocs[idx] <= MAX_HELPER_UNPOLLED_ALLOC_OPS
            && (allow_loops || !has_backward_jump(&module.functions[idx]))
    };
    let mut state = vec![HelperDispatchState::Unvisited; n];
    let mut stack: Vec<(usize, usize, u32, u32, bool)> = Vec::new();

    for start in 0..n {
        if !matches!(state[start], HelperDispatchState::Unvisited) {
            continue;
        }
        if !eligible_self(start) {
            state[start] = HelperDispatchState::Done(None);
            continue;
        }
        state[start] = HelperDispatchState::Visiting;
        stack.push((start, 0, 0, 0, false));

        while let Some((u, pc, max_callee_bytes, sum_callee_allocs, unsafe_path)) = stack.pop() {
            if unsafe_path {
                state[u] = HelperDispatchState::Done(None);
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
                    || fn_ids[v].is_none()
                    || argc > module.functions[v].arity
                    || !module.functions[v].upvalues.is_empty()
                {
                    continue;
                }
                match state[v] {
                    HelperDispatchState::Visiting | HelperDispatchState::Done(None) => {
                        cur_unsafe = true;
                        break;
                    }
                    HelperDispatchState::Done(Some((callee_bytes, callee_allocs))) => {
                        cur_max_bytes = cur_max_bytes.max(callee_bytes);
                        cur_sum_allocs = cur_sum_allocs.saturating_add(callee_allocs);
                        if own_bytes[u].saturating_add(cur_max_bytes) > MAX_NATIVE_STACK_BYTES
                            || own_allocs[u].saturating_add(cur_sum_allocs)
                                > MAX_HELPER_UNPOLLED_ALLOC_OPS
                        {
                            cur_unsafe = true;
                            break;
                        }
                    }
                    HelperDispatchState::Unvisited => {
                        if !eligible_self(v) {
                            state[v] = HelperDispatchState::Done(None);
                            cur_unsafe = true;
                            break;
                        }
                        stack.push((u, idx, cur_max_bytes, cur_sum_allocs, false));
                        state[v] = HelperDispatchState::Visiting;
                        stack.push((v, 0, 0, 0, false));
                        paused = true;
                        break;
                    }
                }
            }

            if paused {
                continue;
            }

            let total_bytes = own_bytes[u].saturating_add(cur_max_bytes);
            let total_allocs = own_allocs[u].saturating_add(cur_sum_allocs);
            let res = if cur_unsafe
                || total_bytes > MAX_NATIVE_STACK_BYTES
                || total_allocs > MAX_HELPER_UNPOLLED_ALLOC_OPS
            {
                None
            } else {
                Some((total_bytes, total_allocs))
            };
            state[u] = HelperDispatchState::Done(res);
            if let Some(parent) = stack.last_mut() {
                match res {
                    None => parent.4 = true,
                    Some((bytes, allocs)) => {
                        parent.2 = parent.2.max(bytes);
                        parent.3 = parent.3.saturating_add(allocs);
                        if own_bytes[parent.0].saturating_add(parent.2) > MAX_NATIVE_STACK_BYTES
                            || own_allocs[parent.0].saturating_add(parent.3)
                                > MAX_HELPER_UNPOLLED_ALLOC_OPS
                        {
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
            HelperDispatchState::Done(Some((bytes, _))) => Some(bytes),
            _ => None,
        })
        .collect()
}

/// Direct calls spill roots at the call site, so compiled loops can poll
/// GC on back edges. Recursive and oversized call trees still need the VM.
pub(crate) fn plan_direct_calls(
    module: &CompiledModule,
    fn_ids: &[Option<ClFuncId>],
) -> Vec<Option<ClFuncId>> {
    compute_dispatch_budget(module, fn_ids, true)
        .into_iter()
        .zip(fn_ids)
        .map(|(budget, id)| budget.and(*id))
        .collect()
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
}

/// Plans the native function table of `module`, which helper dispatch reads
/// to call compiled functions directly.
pub(crate) fn plan_native_fns(
    module: &CompiledModule,
    fn_ids: &[Option<ClFuncId>],
) -> Vec<NativeFnPlan> {
    let stack_bytes = compute_dispatch_budget(module, fn_ids, false);
    fn_ids
        .iter()
        .zip(&stack_bytes)
        .zip(&module.functions)
        .map(|((id, bytes), proto)| NativeFnPlan {
            direct: match (*id, *bytes) {
                (Some(fid), Some(bytes)) if proto.arity <= MAX_DIRECT_ARITY => Some((fid, bytes)),
                _ => None,
            },
            arity: proto.arity,
            has_upvalues: !proto.upvalues.is_empty(),
        })
        .collect()
}
