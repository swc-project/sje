//! Cross-table validation helpers used during `.sjec` decoding.
//!
//! These helpers check that every index in constants, tables, and instructions refers to an entry
//! that exists, so that the VM and AOT runtime never index a table or register file out of range.

use std::mem::MaybeUninit;

use crate::ir::{FunctionProto, MODULE_NAME_ALL, MODULE_NAME_DEFERRED};

/// Inline stack capacity for deferred `MakeClosure` / `CallKnown` upvalue checks.
const DEFERRED_PROTO_INLINE_CAP: usize = 32;

/// Deferred `(caller_fn_idx, callee_proto_id)` pairs collected while decoding function bytecode.
///
/// Checking `proto_id < fn_count` happens immediately per function, while verifying that every
/// upvalue of `functions[proto_id]` exists in `functions[caller_fn_idx]` is deferred until all
/// functions are decoded — and skipped completely when no function in the module captures upvalues.
pub(crate) struct DeferredProtos {
    inline: [MaybeUninit<(u32, u32)>; DEFERRED_PROTO_INLINE_CAP],
    inline_len: usize,
    spill: Vec<(u32, u32)>,
}

impl DeferredProtos {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            inline: [MaybeUninit::uninit(); DEFERRED_PROTO_INLINE_CAP],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, caller_fn: u32, proto_id: u32) {
        if self.inline_len < DEFERRED_PROTO_INLINE_CAP {
            self.inline[self.inline_len].write((caller_fn, proto_id));
            self.inline_len += 1;
        } else {
            self.push_spill(caller_fn, proto_id);
        }
    }

    #[cold]
    #[inline(never)]
    fn push_spill(&mut self, caller_fn: u32, proto_id: u32) {
        self.spill.push((caller_fn, proto_id));
    }

    #[inline(never)]
    pub(crate) fn validate(&self, functions: &[FunctionProto]) -> Result<(), &'static str> {
        let check_pair = |caller_idx: u32, proto_id: u32| -> Result<(), &'static str> {
            let proto = &functions[proto_id as usize];
            if !proto.upvalues.is_empty() {
                let caller = &functions[caller_idx as usize];
                let num_local_cells = caller.num_local_cells;
                let num_upvalues = caller.upvalues.len();
                for uv in &proto.upvalues {
                    let ok = if uv.is_local {
                        uv.index < num_local_cells
                    } else {
                        (uv.index as usize) < num_upvalues
                    };
                    if !ok {
                        return Err("instruction operand out of range");
                    }
                }
            }
            Ok(())
        };

        for slot in &self.inline[..self.inline_len] {
            // SAFETY: `0..self.inline_len` slots were initialized by `push`.
            let &(caller_idx, proto_id) = unsafe { slot.assume_init_ref() };
            check_pair(caller_idx, proto_id)?;
        }
        for &(caller_idx, proto_id) in &self.spill {
            check_pair(caller_idx, proto_id)?;
        }
        Ok(())
    }
}

/// Running maximum operand indices observed while decoding one function's bytecode.
///
/// Initializing each bound to `-1` lets empty tables (`len == 0`) pass when no instruction
/// references them and reject index `0` as soon as any instruction uses it, without adding `+ 1`
/// per operand.
#[derive(Clone, Copy)]
pub(crate) struct CodeBounds {
    pub(crate) max_reg: i32,
    pub(crate) max_cell: i32,
    pub(crate) max_upval: i32,
    pub(crate) max_str: i64,
    pub(crate) max_pc: i64,
    pub(crate) max_const: i64,
    pub(crate) max_ic: i64,
    pub(crate) max_proto: i64,
    pub(crate) max_site: i64,
}

impl CodeBounds {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            max_reg: -1,
            max_cell: -1,
            max_upval: -1,
            max_str: -1,
            max_pc: -1,
            max_const: -1,
            max_ic: -1,
            max_proto: -1,
            max_site: -1,
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check(
        &self,
        num_regs: u16,
        num_local_cells: u16,
        num_upvalues: usize,
        code_len: usize,
        ic_count: u32,
        strings_len: usize,
        constants_len: usize,
        fn_count: usize,
    ) -> bool {
        self.max_reg < num_regs as i32
            && self.max_cell < num_local_cells as i32
            && (self.max_upval as i64) < num_upvalues as i64
            && self.max_str < strings_len as i64
            && self.max_pc < code_len as i64
            && self.max_const < constants_len as i64
            && self.max_ic < ic_count as i64
            && self.max_proto < fn_count as i64
    }
}

/// Subset of [`CodeBounds`] updated by cold rare instructions.
pub(crate) struct RareBounds {
    pub(crate) max_reg: i32,
    pub(crate) max_str: i64,
    pub(crate) max_const: i64,
}

impl RareBounds {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            max_reg: -1,
            max_str: -1,
            max_const: -1,
        }
    }
}

/// Highest register index required by `count` contiguous registers starting at `start`.
///
/// `start + count <= num_regs` holds iff `start as i32 + count as i32 - 1 < num_regs as i32`.
#[inline(always)]
pub(crate) fn regs_max_reg(start: u16, count: u16) -> i32 {
    start as i32 + count as i32 - 1
}

/// Highest register index required by call arguments `(start, argc)`.
///
/// `argc == u16::MAX` means `start` holds an argument array register.
#[inline(always)]
pub(crate) fn args_max_reg(start: u16, argc: u16) -> i32 {
    if argc == u16::MAX {
        start as i32
    } else {
        regs_max_reg(start, argc)
    }
}

/// Highest register index required by an optional register operand (`u16::MAX` when absent).
#[inline(always)]
pub(crate) fn opt_reg_max(reg: u16) -> i32 {
    if reg == u16::MAX { -1 } else { reg as i32 }
}

/// Returns whether `idx` names a valid module import/re-export string or sentinel.
#[inline(always)]
pub(crate) fn is_valid_import_name(idx: u32, strings_len: usize) -> bool {
    (idx as usize) < strings_len || idx == MODULE_NAME_ALL || idx == MODULE_NAME_DEFERRED
}

#[cold]
#[inline(never)]
pub(crate) fn is_valid_bigint_const(strings: &[String], idx: u32) -> bool {
    strings
        .get(idx as usize)
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

#[cold]
#[inline(never)]
pub(crate) fn is_valid_utf16_const(strings: &[String], idx: u32) -> bool {
    strings.get(idx as usize).is_some_and(|hex| {
        !hex.is_empty() && hex.len().is_multiple_of(4) && hex.bytes().all(|b| b.is_ascii_hexdigit())
    })
}
