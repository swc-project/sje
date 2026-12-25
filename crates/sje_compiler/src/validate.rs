//! Cross-table validation of a decoded `.sjec` module.
//!
//! The binary decoder checks the wire structure only. This pass checks that every index in the
//! constants, the tables, and the instructions refers to an entry that exists, so that the VM and
//! the AOT runtime never index a table or a register file out of range.

use crate::ir::{
    CompiledModule, ConstValue, FunctionProto, Instr, MODULE_NAME_ALL, MODULE_NAME_DEFERRED,
};

/// Checks the references in `module`. Returns the reason for the first invalid reference.
pub(crate) fn validate_module(module: &CompiledModule) -> Result<(), &'static str> {
    let strings = module.strings.len();
    let str_ok = |idx: u32| (idx as usize) < strings;

    if module.functions.is_empty() {
        return Err("module has no entry function");
    }
    for constant in &module.constants {
        match *constant {
            ConstValue::Str(idx) if !str_ok(idx) => return Err("string constant out of range"),
            ConstValue::BigInt(idx)
                if !module.strings.get(idx as usize).is_some_and(|digits| {
                    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
                }) =>
            {
                return Err("invalid BigInt constant");
            }
            _ => {}
        }
    }
    for (cooked, raw) in &module.template_sites {
        if !cooked.iter().chain(raw).all(|&idx| str_ok(idx)) {
            return Err("template string out of range");
        }
    }
    if !module.module_deps.iter().all(|dep| str_ok(dep.spec)) {
        return Err("module dependency out of range");
    }
    let import_name_ok =
        |idx: u32| str_ok(idx) || idx == MODULE_NAME_ALL || idx == MODULE_NAME_DEFERRED;
    let record = &module.module_record;
    if !record
        .imports
        .iter()
        .all(|e| str_ok(e.request) && import_name_ok(e.import_name))
        || !record
            .local_exports
            .iter()
            .all(|e| str_ok(e.export_name) && str_ok(e.local_name))
        || !record
            .indirect_exports
            .iter()
            .all(|e| str_ok(e.export_name) && str_ok(e.request) && import_name_ok(e.import_name))
        || !record.star_exports.iter().all(|&request| str_ok(request))
    {
        return Err("module record entry out of range");
    }

    for func in &module.functions {
        let cx = FuncCx::new(module, func);
        if !str_ok(func.name_str) {
            return Err("function name out of range");
        }
        let source = func.source;
        if !source.is_empty()
            && !(module.source.is_char_boundary(source.start as usize)
                && module.source.is_char_boundary(source.end as usize))
        {
            return Err("function source range out of range");
        }
        cx.check_function()?;
    }
    Ok(())
}

/// Table sizes and limits that the references in one function must respect.
struct FuncCx<'a> {
    module: &'a CompiledModule,
    func: &'a FunctionProto,
    num_regs: usize,
    code_len: usize,
}

impl<'a> FuncCx<'a> {
    fn new(module: &'a CompiledModule, func: &'a FunctionProto) -> Self {
        Self {
            module,
            func,
            num_regs: func.num_regs as usize,
            code_len: func.code.len(),
        }
    }

    fn check_function(&self) -> Result<(), &'static str> {
        let func = self.func;
        if !func.captured_params.iter().all(|&(param, cell)| {
            self.reg(param) && (cell as usize) < func.num_local_cells as usize
        }) {
            return Err("captured parameter out of range");
        }
        if !func.handlers.iter().all(|h| {
            self.region(h.try_start, h.try_end) && self.pc(h.catch_pc) && self.reg(h.catch_reg)
        }) || !func.return_handlers.iter().all(|h| {
            self.region(h.try_start, h.try_end) && self.pc(h.handler_pc) && self.reg(h.ret_reg)
        }) {
            return Err("exception handler out of range");
        }
        // Execution must not run past the end of the code.
        if !matches!(
            func.code.last(),
            Some(Instr::Return { .. } | Instr::Throw { .. } | Instr::Jump { .. })
        ) {
            return Err("function code does not end with a terminator");
        }
        for instr in &func.code {
            if !self.instr_ok(instr) {
                return Err("instruction operand out of range");
            }
        }
        Ok(())
    }

    fn reg(&self, reg: u16) -> bool {
        (reg as usize) < self.num_regs
    }

    /// Whether `count` registers from `start` exist.
    fn regs(&self, start: u16, count: u16) -> bool {
        start as usize + count as usize <= self.num_regs
    }

    /// Whether the registers of a call exist. `argc == u16::MAX` means that `args_start` holds
    /// an array of the arguments.
    fn args(&self, start: u16, argc: u16) -> bool {
        if argc == u16::MAX {
            self.reg(start)
        } else {
            self.regs(start, argc)
        }
    }

    /// Whether a register operand that is `u16::MAX` when absent exists.
    fn opt_reg(&self, reg: u16) -> bool {
        reg == u16::MAX || self.reg(reg)
    }

    fn str(&self, idx: u32) -> bool {
        (idx as usize) < self.module.strings.len()
    }

    fn pc(&self, pc: u32) -> bool {
        (pc as usize) < self.code_len
    }

    fn region(&self, start: u32, end: u32) -> bool {
        start <= end && end as usize <= self.code_len
    }

    fn cell(&self, slot: u16) -> bool {
        slot < self.func.num_local_cells
    }

    fn upvalue(&self, idx: u16) -> bool {
        (idx as usize) < self.func.upvalues.len()
    }

    fn ic(&self, ic: u32) -> bool {
        ic < self.func.ic_count
    }

    /// Whether the function `proto_id` exists and captures only cells that this function has.
    fn proto(&self, proto_id: u32) -> bool {
        self.module
            .functions
            .get(proto_id as usize)
            .is_some_and(|proto| {
                proto.upvalues.iter().all(|uv| {
                    if uv.is_local {
                        self.cell(uv.index)
                    } else {
                        self.upvalue(uv.index)
                    }
                })
            })
    }

    fn instr_ok(&self, instr: &Instr) -> bool {
        match *instr {
            Instr::LoadConst { dst, idx } => {
                self.reg(dst) && (idx as usize) < self.module.constants.len()
            }
            Instr::LoadInt { dst, .. }
            | Instr::LoadUndef { dst }
            | Instr::LoadNull { dst }
            | Instr::LoadTrue { dst }
            | Instr::LoadFalse { dst }
            | Instr::LoadThis { dst }
            | Instr::LoadEmpty { dst }
            | Instr::LoadNewTarget { dst }
            | Instr::LoadArguments { dst }
            | Instr::NewObject { dst, .. }
            | Instr::AllocPrivateBrand { dst }
            | Instr::GetSuperBase { dst }
            | Instr::LoadImportMeta { dst } => self.reg(dst),
            Instr::CoerceThis | Instr::Nop => true,
            Instr::Move { dst, src }
            | Instr::Neg { dst, src }
            | Instr::BitNot { dst, src }
            | Instr::ToNumber { dst, src }
            | Instr::ToString { dst, src }
            | Instr::Not { dst, src }
            | Instr::TypeOf { dst, src }
            | Instr::ToPropKey { dst, src }
            | Instr::ToNumeric { dst, src }
            | Instr::GetIterator { dst, src, .. } => self.reg(dst) && self.reg(src),
            Instr::GetGlobal { dst, name }
            | Instr::GetGlobalOrUndef { dst, name }
            | Instr::DeleteGlobal { dst, name }
            | Instr::GetSuperProp { dst, key: name } => self.reg(dst) && self.str(name),
            Instr::SetGlobal { name, src }
            | Instr::InitGlobal { name, src }
            | Instr::CheckTdz { src, name } => self.reg(src) && self.str(name),
            Instr::DeclareGlobals { decls: msg }
            | Instr::ThrowTypeError { msg }
            | Instr::ThrowReferenceError { msg } => self.str(msg),
            Instr::GetUpval { dst, idx } => self.reg(dst) && self.upvalue(idx),
            Instr::SetUpval { idx, src } => self.upvalue(idx) && self.reg(src),
            Instr::GetLocalCell { dst, slot } => self.reg(dst) && self.cell(slot),
            Instr::SetLocalCell { slot, src } => self.cell(slot) && self.reg(src),
            Instr::ReboxLocalCell { slot } => self.cell(slot),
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
            }
            | Instr::ObjectRest {
                dst,
                src: lhs,
                excluded: rhs,
            }
            | Instr::GetSuperRef {
                dst,
                base: lhs,
                key: rhs,
            }
            | Instr::MakeSuppressedError {
                dst,
                error: lhs,
                suppressed: rhs,
            }
            | Instr::IterStep {
                dst_val: dst,
                dst_done: lhs,
                iter: rhs,
            } => self.reg(dst) && self.reg(lhs) && self.reg(rhs),
            Instr::AddIntImm { dst, lhs, .. } | Instr::SubIntImm { dst, lhs, .. } => {
                self.reg(dst) && self.reg(lhs)
            }
            Instr::Inc { reg }
            | Instr::Dec { reg }
            | Instr::Dispose { reg, .. }
            | Instr::FreezeObject { obj: reg }
            | Instr::EnterWith { obj: reg }
            | Instr::ExportStar { ns: reg }
            | Instr::Return { val: reg }
            | Instr::Throw { val: reg }
            | Instr::IterClose { iter: reg } => self.reg(reg),
            Instr::AddDisposable { dst, src, .. } => self.reg(dst) && self.reg(src),
            Instr::NewDecoratorContext {
                dst, name, inits, ..
            } => self.reg(dst) && self.reg(name) && self.reg(inits),
            Instr::CloseDecoratorContext { ctx } => self.reg(ctx),
            Instr::RunInitializers {
                list,
                this_reg,
                val,
                ..
            } => self.reg(list) && self.reg(this_reg) && self.reg(val),
            Instr::Jump { target } => self.pc(target),
            Instr::JumpIfFalse { cond: reg, target }
            | Instr::JumpIfTrue { cond: reg, target }
            | Instr::JumpIfNullish { val: reg, target }
            | Instr::JumpIfNotNullish { val: reg, target }
            | Instr::LtIntImmJumpFalse {
                lhs: reg, target, ..
            } => self.reg(reg) && self.pc(target),
            Instr::LtJumpFalse { lhs, rhs, target } | Instr::LeJumpFalse { lhs, rhs, target } => {
                self.reg(lhs) && self.reg(rhs) && self.pc(target)
            }
            Instr::NewArray { dst, start, count } => self.reg(dst) && self.regs(start, count),
            Instr::ArrayPush { arr: a, val: b }
            | Instr::ArraySpread { arr: a, src: b }
            | Instr::ObjectSpread { obj: a, src: b }
            | Instr::SetProto { obj: a, proto: b }
            | Instr::SetHomeObject { func: a, home: b }
            | Instr::SetSuperCtor {
                func: a,
                super_ctor: b,
            }
            | Instr::SetFieldInit {
                func: a,
                init_fn: b,
            }
            | Instr::ToElemKey { obj: a, key: b }
            | Instr::GetSuperElem { dst: a, key: b }
            | Instr::Yield { dst: a, val: b }
            | Instr::Await { dst: a, val: b }
            | Instr::ObjectKeys { dst: a, obj: b } => self.reg(a) && self.reg(b),
            Instr::GetProp { dst, obj, key, ic } => {
                self.reg(dst) && self.reg(obj) && self.str(key) && self.ic(ic)
            }
            Instr::SetProp { obj, key, val, ic } => {
                self.reg(obj) && self.str(key) && self.reg(val) && self.ic(ic)
            }
            Instr::SetElem { obj, key, val }
            | Instr::DefineDataProp { obj, key, val }
            | Instr::DefineMethod {
                obj,
                key,
                func: val,
                ..
            }
            | Instr::DefineAccessor {
                obj,
                key,
                func: val,
                ..
            } => self.reg(obj) && self.reg(key) && self.reg(val),
            Instr::SetFunctionName { func, key, .. } => self.reg(func) && self.reg(key),
            Instr::DefineOwnProp { obj, key, val } => {
                self.reg(obj) && self.str(key) && self.reg(val)
            }
            Instr::ForInHas {
                state,
                obj,
                key,
                idx,
            } => self.reg(state) && self.reg(obj) && self.reg(key) && self.reg(idx),
            Instr::GetTemplateObject { dst, site_id } => {
                self.reg(dst) && (site_id as usize) < self.module.template_sites.len()
            }
            Instr::SuperCall {
                dst,
                args_start,
                argc,
            } => self.reg(dst) && self.args(args_start, argc),
            Instr::SuperCallFrom {
                dst,
                func,
                args_start,
                argc,
            } => {
                self.reg(dst) && (func as usize + 1) < self.num_regs && self.args(args_start, argc)
            }
            Instr::DefinePrivate {
                obj, brand, val, ..
            }
            | Instr::SetPrivate {
                obj, brand, val, ..
            } => self.reg(obj) && self.reg(brand) && self.reg(val),
            Instr::GetPrivate {
                dst, obj, brand, ..
            }
            | Instr::HasPrivate {
                dst, obj, brand, ..
            } => self.reg(dst) && self.reg(obj) && self.reg(brand),
            Instr::GetWithBinding { dst, obj, name } => {
                self.reg(dst) && self.reg(obj) && self.str(name)
            }
            Instr::SetWithBinding { obj, name, src } => {
                self.reg(obj) && self.str(name) && self.reg(src)
            }
            Instr::ResolveWith {
                dst,
                name,
                objs,
                count,
            } => self.reg(dst) && self.str(name) && self.regs(objs, count),
            Instr::MakeClosure { dst, proto_id } => self.reg(dst) && self.proto(proto_id),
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
            } => self.reg(dst) && self.reg(callee) && self.args(args_start, argc),
            Instr::CallWithThis {
                dst,
                callee,
                this_reg,
                args_start,
                argc,
            } => {
                self.reg(dst)
                    && self.reg(callee)
                    && self.reg(this_reg)
                    && self.args(args_start, argc)
            }
            Instr::DirectEval {
                dst,
                callee,
                args_start,
                argc,
                ctx,
            } => self.reg(dst) && self.reg(callee) && self.args(args_start, argc) && self.str(ctx),
            Instr::SetSuperRef { base, key, val, .. } => {
                self.reg(base) && self.reg(key) && self.reg(val)
            }
            Instr::CallMethod {
                dst,
                obj,
                key,
                args_start,
                argc,
                ic,
            } => {
                self.reg(dst)
                    && self.reg(obj)
                    && self.str(key)
                    && self.args(args_start, argc)
                    && self.ic(ic)
            }
            Instr::CallKnown {
                dst,
                proto_id,
                args_start,
                argc,
            } => self.reg(dst) && self.proto(proto_id) && self.args(args_start, argc),
            Instr::CallSpread {
                dst,
                callee,
                this_reg,
                args_arr,
            } => self.reg(dst) && self.reg(callee) && self.reg(this_reg) && self.reg(args_arr),
            Instr::ConstructSpread {
                dst,
                callee,
                args_arr,
            } => self.reg(dst) && self.reg(callee) && self.reg(args_arr),
            Instr::NewRegExp {
                dst,
                pattern,
                flags,
            } => self.reg(dst) && self.str(pattern) && self.str(flags),
            Instr::NewRegExpUtf16 {
                dst,
                pattern,
                flags,
            } => {
                self.reg(dst) && (pattern as usize) < self.module.constants.len() && self.str(flags)
            }
            Instr::ImportModule { dst, spec, .. } => self.reg(dst) && self.str(spec),
            Instr::DynamicImport { dst, spec, opts }
            | Instr::DynamicImportSource { dst, spec, opts }
            | Instr::DynamicImportDefer { dst, spec, opts } => {
                self.reg(dst) && self.reg(spec) && self.opt_reg(opts)
            }
            Instr::ExportBinding { name, val } => self.str(name) && self.reg(val),
            Instr::ReexportBinding { name, ns, src_name } => {
                self.str(name)
                    && self.reg(ns)
                    && (self.str(src_name)
                        || src_name == MODULE_NAME_ALL
                        || src_name == MODULE_NAME_DEFERRED)
            }
        }
    }
}
