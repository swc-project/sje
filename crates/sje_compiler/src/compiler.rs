//! SWC Next AST & semantic analysis lowering to SJE register bytecode IR.

use rustc_hash::{FxHashMap, FxHashSet};
use swc_next_allocator::Allocator;
use swc_next_ecma_ast::*;
use swc_next_ecma_parser::{CommentMode, NoTokenParserConfig, Options, Parser};
use swc_next_ecma_semantic::{AnalyzeOptions, Semantic, SyntaxChecks};

use crate::{
    ir::{CompiledModule, ConstValue, ExceptionHandler, FunctionProto, Instr, UpvalueDesc},
    optimizer::optimize_module,
};

/// Compilation error with source diagnostic messages.
#[derive(Clone, Debug)]
pub struct CompileError {
    pub message: String,
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CompileError {}

/// Parses, semantically checks, compiles, and optimizes JavaScript source code
/// into a [`CompiledModule`].
pub fn compile_source(source: &str, _filename: &str) -> Result<CompiledModule, CompileError> {
    let allocator = Allocator::default();
    let options = Options {
        source_type: SourceType::Script,
        lang: Lang::Js,
        preserve_parens: false,
        comments: CommentMode::None,
        decode_jsx_html_entities: false,
    };

    let parsed = Parser::init(&allocator, source, options, NoTokenParserConfig).parse();
    if !parsed.diagnostics.is_empty() {
        let msgs: Vec<String> = parsed
            .diagnostics
            .iter()
            .map(|d| d.message.to_string())
            .collect();
        return Err(CompileError {
            message: format!("SyntaxError: {}", msgs.join("; ")),
        });
    }

    let sem_ret = swc_next_ecma_semantic::analyze(
        &parsed.ast,
        AnalyzeOptions {
            check_syntax: SyntaxChecks::all(),
        },
    );
    if !sem_ret.diagnostics.is_empty() {
        let msgs: Vec<String> = sem_ret
            .diagnostics
            .iter()
            .map(|d| d.message.to_string())
            .collect();
        return Err(CompileError {
            message: format!("SyntaxError: {}", msgs.join("; ")),
        });
    }

    let semantic = sem_ret.semantic.semantic();
    let mut module = parsed.ast.with(|ast| {
        let mut ctx = ModuleCompiler::new(ast, semantic);
        ctx.compile_program(ast.root_program())?;
        Ok(ctx.finish())
    })?;

    optimize_module(&mut module);
    Ok(module)
}

#[derive(Clone, Copy, Debug)]
enum VarStorage {
    /// Stored directly in a flat register of the current function.
    LocalReg(u16),
    /// Stored in a heap upvalue cell owned by the current function.
    LocalCell(u16),
    /// Captured from an enclosing function's upvalue table.
    Upvalue(u16),
}

#[derive(Clone, Debug)]
struct LocalBinding {
    name: String,
    storage: VarStorage,
    scope_depth: u32,
}

#[derive(Clone, Debug)]
struct LoopContext {
    label: Option<String>,
    break_jumps: Vec<usize>,
    continue_jumps: Vec<usize>,
    is_switch: bool,
}

struct FunctionBuilder {
    name_str: u32,
    arity: u16,
    has_rest: bool,
    is_arrow: bool,
    is_top_level: bool,
    code: Vec<Instr>,
    handlers: Vec<ExceptionHandler>,
    ic_count: u32,
    next_reg: u16,
    max_regs: u16,
    num_local_cells: u16,
    captured_params: Vec<(u16, u16)>,
    upvalues: Vec<UpvalueDesc>,
    upvalue_map: FxHashMap<String, u16>,
    locals: Vec<LocalBinding>,
    scope_depth: u32,
    loops: Vec<LoopContext>,
    /// Register holding the last top-level expression statement result (for script eval).
    completion_reg: Option<u16>,
}

impl FunctionBuilder {
    fn new(name_str: u32, arity: u16, has_rest: bool, is_arrow: bool, is_top_level: bool) -> Self {
        let param_regs = arity + u16::from(has_rest);
        Self {
            name_str,
            arity,
            has_rest,
            is_arrow,
            is_top_level,
            code: Vec::with_capacity(64),
            handlers: Vec::new(),
            ic_count: 0,
            next_reg: param_regs,
            max_regs: param_regs.max(1),
            num_local_cells: 0,
            captured_params: Vec::new(),
            upvalues: Vec::new(),
            upvalue_map: FxHashMap::default(),
            locals: Vec::new(),
            scope_depth: 0,
            loops: Vec::new(),
            completion_reg: None,
        }
    }

    #[inline]
    fn alloc_reg(&mut self) -> u16 {
        let r = self.next_reg;
        self.next_reg += 1;
        if self.next_reg > self.max_regs {
            self.max_regs = self.next_reg;
        }
        r
    }

    #[inline]
    fn alloc_regs(&mut self, count: u16) -> u16 {
        let start = self.next_reg;
        self.next_reg += count;
        if self.next_reg > self.max_regs {
            self.max_regs = self.next_reg;
        }
        start
    }

    #[inline]
    fn alloc_ic(&mut self) -> u32 {
        let id = self.ic_count;
        self.ic_count += 1;
        id
    }

    #[inline]
    fn emit(&mut self, instr: Instr) -> usize {
        let pc = self.code.len();
        self.code.push(instr);
        pc
    }

    #[inline]
    fn current_pc(&self) -> u32 {
        self.code.len() as u32
    }

    fn patch_jump(&mut self, jump_pc: usize, target: u32) {
        match &mut self.code[jump_pc] {
            Instr::Jump { target: t }
            | Instr::JumpIfFalse { target: t, .. }
            | Instr::JumpIfTrue { target: t, .. }
            | Instr::JumpIfNullish { target: t, .. }
            | Instr::JumpIfNotNullish { target: t, .. }
            | Instr::LtJumpFalse { target: t, .. }
            | Instr::LeJumpFalse { target: t, .. }
            | Instr::LtIntImmJumpFalse { target: t, .. } => *t = target,
            other => panic!("attempted to patch non-jump instruction: {other:?}"),
        }
    }

    fn declare_local(&mut self, name: String, captured: bool) -> VarStorage {
        let storage = if captured {
            let slot = self.num_local_cells;
            self.num_local_cells += 1;
            VarStorage::LocalCell(slot)
        } else {
            let reg = self.alloc_reg();
            VarStorage::LocalReg(reg)
        };
        self.locals.push(LocalBinding {
            name,
            storage,
            scope_depth: self.scope_depth,
        });
        storage
    }

    fn lookup_local(&self, name: &str) -> Option<VarStorage> {
        for b in self.locals.iter().rev() {
            if b.name == name {
                return Some(b.storage);
            }
        }
        None
    }

    fn finish(self) -> FunctionProto {
        FunctionProto {
            name_str: self.name_str,
            arity: self.arity,
            has_rest: self.has_rest,
            is_arrow: self.is_arrow,
            num_regs: self.max_regs,
            num_local_cells: self.num_local_cells,
            captured_params: self.captured_params,
            upvalues: self.upvalues,
            ic_count: self.ic_count,
            handlers: self.handlers,
            code: self.code,
        }
    }
}

struct ModuleCompiler<'a, 's, B> {
    ast: &'a Ast<'a, B>,
    semantic: &'s Semantic<'a>,
    strings: Vec<String>,
    string_map: FxHashMap<String, u32>,
    constants: Vec<ConstValue>,
    functions: Vec<Option<FunctionProto>>,
    fn_stack: Vec<FunctionBuilder>,
    /// Symbols that are captured by an inner function and must live in upvalue cells.
    captured_symbols: FxHashSet<SymbolId>,
    /// Top-level immutable function declarations (`SymbolId -> proto_id`) eligible
    /// for direct `CallKnown` dispatch.
    known_functions: FxHashMap<SymbolId, u32>,
    /// Same map by name for fallback when a call identifier is unresolved or self-recursive.
    known_functions_by_name: FxHashMap<String, (SymbolId, u32)>,
}

impl<'a, 's, B> ModuleCompiler<'a, 's, B> {
    fn new(ast: &'a Ast<'a, B>, semantic: &'s Semantic<'a>) -> Self {
        let captured_symbols = compute_captured_symbols(semantic);
        Self {
            ast,
            semantic,
            strings: Vec::with_capacity(64),
            string_map: FxHashMap::default(),
            constants: Vec::with_capacity(64),
            functions: Vec::new(),
            fn_stack: Vec::new(),
            captured_symbols,
            known_functions: FxHashMap::default(),
            known_functions_by_name: FxHashMap::default(),
        }
    }

    fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.string_map.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s.to_owned());
        self.string_map.insert(s.to_owned(), id);
        id
    }

    fn add_const(&mut self, val: ConstValue) -> u32 {
        let id = self.constants.len() as u32;
        self.constants.push(val);
        id
    }

    fn cur(&self) -> &FunctionBuilder {
        self.fn_stack.last().expect("active function builder")
    }

    fn cur_mut(&mut self) -> &mut FunctionBuilder {
        self.fn_stack.last_mut().expect("active function builder")
    }

    fn finish(self) -> CompiledModule {
        CompiledModule {
            strings: self.strings,
            constants: self.constants,
            functions: self
                .functions
                .into_iter()
                .map(|f| f.expect("finalized function proto"))
                .collect(),
        }
    }

    fn compile_program(&mut self, program: Program<B>) -> Result<(), CompileError> {
        let main_name = self.intern_str("<main>");
        self.functions.push(None); // reserve proto_id 0
        let mut builder = FunctionBuilder::new(main_name, 0, false, false, true);
        let comp_reg = builder.alloc_reg();
        builder.emit(Instr::LoadUndef { dst: comp_reg });
        builder.completion_reg = Some(comp_reg);
        self.fn_stack.push(builder);

        let body_stmts: Vec<Stmt<B>> = program
            .body(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();

        // Pass 1: Pre-reserve proto_ids for top-level function declarations so
        // mutual recursion and CallKnown optimization work cleanly.
        let mut hoisted_fns: Vec<(Function<B>, u32, String, Option<SymbolId>)> = Vec::new();
        for &stmt in &body_stmts {
            if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
                && let DeclData::Function(func) = self.ast.decl_data(decl)
                && let Some(id) = func.id(self.ast)
            {
                let name = self.ast.get_utf8(id.name(self.ast)).to_owned();
                let sym = self.semantic.symbol_of(id.node_id().into_raw());
                let proto_id = self.functions.len() as u32;
                self.functions.push(None);

                // Eligible for CallKnown if never written to after declaration.
                if let Some(sym_id) = sym {
                    let never_reassigned = self
                        .semantic
                        .uses(sym_id)
                        .iter()
                        .all(|&r| !self.semantic.reference(r).flags.is_write());
                    if never_reassigned {
                        self.known_functions.insert(sym_id, proto_id);
                        self.known_functions_by_name
                            .insert(name.clone(), (sym_id, proto_id));
                    }
                }
                hoisted_fns.push((func, proto_id, name, sym));
            }
        }

        // Compile hoisted top-level functions and bind them to globals.
        for (func, proto_id, name, _sym) in hoisted_fns {
            self.compile_function_into(func, Some(proto_id), false)?;
            let name_str = self.intern_str(&name);
            let tmp = self.cur_mut().alloc_reg();
            self.cur_mut()
                .emit(Instr::MakeClosure { dst: tmp, proto_id });
            self.cur_mut().emit(Instr::SetGlobal {
                name: name_str,
                src: tmp,
            });
            self.cur_mut().next_reg = tmp;
        }

        // Compile remaining top-level statements.
        for &stmt in &body_stmts {
            if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
                && matches!(self.ast.decl_data(decl), DeclData::Function(_))
            {
                continue;
            }
            self.compile_stmt(stmt)?;
        }

        let ret_reg = self.cur().completion_reg.unwrap();
        self.cur_mut().emit(Instr::Return { val: ret_reg });
        let main_proto = self.fn_stack.pop().unwrap().finish();
        self.functions[0] = Some(main_proto);
        Ok(())
    }

    /// Resolves `name` across the function builder stack, creating upvalue
    /// forwarding links if found in an outer function.
    fn resolve_variable(&mut self, name: &str) -> Option<VarStorage> {
        let depth = self.fn_stack.len();
        self.resolve_variable_at(depth - 1, name)
    }

    fn resolve_variable_at(&mut self, fn_idx: usize, name: &str) -> Option<VarStorage> {
        if let Some(storage) = self.fn_stack[fn_idx].lookup_local(name) {
            return Some(storage);
        }
        if fn_idx == 0 {
            return None;
        }
        if let Some(&uv_idx) = self.fn_stack[fn_idx].upvalue_map.get(name) {
            return Some(VarStorage::Upvalue(uv_idx));
        }

        let outer = self.resolve_variable_at(fn_idx - 1, name)?;
        let desc = match outer {
            VarStorage::LocalCell(slot) => UpvalueDesc {
                is_local: true,
                index: slot,
            },
            VarStorage::Upvalue(idx) => UpvalueDesc {
                is_local: false,
                index: idx,
            },
            VarStorage::LocalReg(reg) => {
                // Promote outer local to cell if semantic missed a capture (e.g. dynamic pattern).
                let slot = self.fn_stack[fn_idx - 1].num_local_cells;
                self.fn_stack[fn_idx - 1].num_local_cells += 1;
                if let Some(binding) = self.fn_stack[fn_idx - 1]
                    .locals
                    .iter_mut()
                    .rev()
                    .find(|b| b.name == name)
                {
                    binding.storage = VarStorage::LocalCell(slot);
                }
                // Copy current register into cell if param.
                if reg < self.fn_stack[fn_idx - 1].arity {
                    self.fn_stack[fn_idx - 1].captured_params.push((reg, slot));
                }
                UpvalueDesc {
                    is_local: true,
                    index: slot,
                }
            }
        };

        let uv_idx = self.fn_stack[fn_idx].upvalues.len() as u16;
        self.fn_stack[fn_idx].upvalues.push(desc);
        self.fn_stack[fn_idx]
            .upvalue_map
            .insert(name.to_owned(), uv_idx);
        Some(VarStorage::Upvalue(uv_idx))
    }

    fn emit_load_var(&mut self, dst: u16, name: &str) {
        match self.resolve_variable(name) {
            Some(VarStorage::LocalReg(r)) => {
                if dst != r {
                    self.cur_mut().emit(Instr::Move { dst, src: r });
                }
            }
            Some(VarStorage::LocalCell(slot)) => {
                self.cur_mut().emit(Instr::GetLocalCell { dst, slot });
            }
            Some(VarStorage::Upvalue(idx)) => {
                self.cur_mut().emit(Instr::GetUpval { dst, idx });
            }
            None => {
                let name_id = self.intern_str(name);
                self.cur_mut().emit(Instr::GetGlobal { dst, name: name_id });
            }
        }
    }

    fn emit_store_var(&mut self, name: &str, src: u16) {
        match self.resolve_variable(name) {
            Some(VarStorage::LocalReg(r)) => {
                if r != src {
                    self.cur_mut().emit(Instr::Move { dst: r, src });
                }
            }
            Some(VarStorage::LocalCell(slot)) => {
                self.cur_mut().emit(Instr::SetLocalCell { slot, src });
            }
            Some(VarStorage::Upvalue(idx)) => {
                self.cur_mut().emit(Instr::SetUpval { idx, src });
            }
            None => {
                let name_id = self.intern_str(name);
                self.cur_mut().emit(Instr::SetGlobal { name: name_id, src });
            }
        }
    }

    fn enter_scope(&mut self) {
        self.cur_mut().scope_depth += 1;
    }

    fn leave_scope(&mut self) {
        let cur = self.cur_mut();
        let depth = cur.scope_depth;
        while cur.locals.last().is_some_and(|l| l.scope_depth == depth) {
            cur.locals.pop();
        }
        cur.scope_depth -= 1;
    }

    fn compile_stmt(&mut self, stmt: Stmt<B>) -> Result<(), CompileError> {
        match self.ast.stmt_data(stmt) {
            StmtData::EmptyStatement(_) | StmtData::DebuggerStatement(_) => Ok(()),
            StmtData::BlockStatement(block) => {
                self.enter_scope();
                let stmts: Vec<Stmt<B>> = block
                    .body(self.ast)
                    .iter()
                    .map(|id| self.ast.get_node_in_sub_range(id))
                    .collect();
                for s in stmts {
                    self.compile_stmt(s)?;
                }
                self.leave_scope();
                Ok(())
            }
            StmtData::ExpressionStatement(expr_stmt) => {
                let expr = expr_stmt.expression(self.ast);
                if let Some(comp_reg) = self.cur().completion_reg {
                    self.compile_expr_into(expr, comp_reg)?;
                } else {
                    let save = self.cur().next_reg;
                    let dst = self.cur_mut().alloc_reg();
                    self.compile_expr_into(expr, dst)?;
                    self.cur_mut().next_reg = save;
                }
                Ok(())
            }
            StmtData::Declaration(decl) => self.compile_decl(decl),
            StmtData::IfStatement(if_stmt) => {
                let save = self.cur().next_reg;
                let cond_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(if_stmt.test(self.ast), cond_reg)?;
                let jump_else = self.cur_mut().emit(Instr::JumpIfFalse {
                    cond: cond_reg,
                    target: 0,
                });
                self.cur_mut().next_reg = save;

                self.compile_stmt(if_stmt.consequent(self.ast))?;

                if let Some(alt) = if_stmt.alternate(self.ast) {
                    let jump_end = self.cur_mut().emit(Instr::Jump { target: 0 });
                    let else_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(jump_else, else_pc);
                    self.compile_stmt(alt)?;
                    let end_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(jump_end, end_pc);
                } else {
                    let end_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(jump_else, end_pc);
                }
                Ok(())
            }
            StmtData::WhileStatement(w) => self.compile_while(w, None),
            StmtData::DoWhileStatement(dw) => self.compile_do_while(dw, None),
            StmtData::ForStatement(f) => self.compile_for(f, None),
            StmtData::ForOfStatement(fof) => self.compile_for_of(fof, None),
            StmtData::ForInStatement(fin) => self.compile_for_in(fin, None),
            StmtData::SwitchStatement(sw) => self.compile_switch(sw, None),
            StmtData::LabeledStatement(labeled) => {
                let label = self
                    .ast
                    .get_utf8(labeled.label(self.ast).name(self.ast))
                    .to_owned();
                let body = labeled.body(self.ast);
                match self.ast.stmt_data(body) {
                    StmtData::WhileStatement(w) => self.compile_while(w, Some(label)),
                    StmtData::DoWhileStatement(dw) => self.compile_do_while(dw, Some(label)),
                    StmtData::ForStatement(f) => self.compile_for(f, Some(label)),
                    StmtData::ForOfStatement(fof) => self.compile_for_of(fof, Some(label)),
                    StmtData::ForInStatement(fin) => self.compile_for_in(fin, Some(label)),
                    StmtData::SwitchStatement(sw) => self.compile_switch(sw, Some(label)),
                    _ => {
                        self.cur_mut().loops.push(LoopContext {
                            label: Some(label),
                            break_jumps: Vec::new(),
                            continue_jumps: Vec::new(),
                            is_switch: true,
                        });
                        self.compile_stmt(body)?;
                        let ctx = self.cur_mut().loops.pop().unwrap();
                        let end_pc = self.cur().current_pc();
                        for jp in ctx.break_jumps {
                            self.cur_mut().patch_jump(jp, end_pc);
                        }
                        Ok(())
                    }
                }
            }
            StmtData::BreakStatement(brk) => {
                let target_label = brk
                    .label(self.ast)
                    .map(|l| self.ast.get_utf8(l.name(self.ast)).to_owned());
                let jp = self.cur_mut().emit(Instr::Jump { target: 0 });
                let loop_ctx = if let Some(lbl) = target_label {
                    self.cur_mut()
                        .loops
                        .iter_mut()
                        .rev()
                        .find(|c| c.label.as_deref() == Some(lbl.as_str()))
                } else {
                    self.cur_mut().loops.last_mut()
                };
                if let Some(ctx) = loop_ctx {
                    ctx.break_jumps.push(jp);
                    Ok(())
                } else {
                    Err(CompileError {
                        message: "SyntaxError: Illegal break statement".to_owned(),
                    })
                }
            }
            StmtData::ContinueStatement(cont) => {
                let target_label = cont
                    .label(self.ast)
                    .map(|l| self.ast.get_utf8(l.name(self.ast)).to_owned());
                let jp = self.cur_mut().emit(Instr::Jump { target: 0 });
                let loop_ctx = if let Some(lbl) = target_label {
                    self.cur_mut()
                        .loops
                        .iter_mut()
                        .rev()
                        .find(|c| !c.is_switch && c.label.as_deref() == Some(lbl.as_str()))
                } else {
                    self.cur_mut().loops.iter_mut().rev().find(|c| !c.is_switch)
                };
                if let Some(ctx) = loop_ctx {
                    ctx.continue_jumps.push(jp);
                    Ok(())
                } else {
                    Err(CompileError {
                        message: "SyntaxError: Illegal continue statement".to_owned(),
                    })
                }
            }
            StmtData::ReturnStatement(ret) => {
                let save = self.cur().next_reg;
                let dst = self.cur_mut().alloc_reg();
                if let Some(arg) = ret.argument(self.ast) {
                    self.compile_expr_into(arg, dst)?;
                } else {
                    self.cur_mut().emit(Instr::LoadUndef { dst });
                }
                self.cur_mut().emit(Instr::Return { val: dst });
                self.cur_mut().next_reg = save;
                Ok(())
            }
            StmtData::ThrowStatement(thr) => {
                let save = self.cur().next_reg;
                let dst = self.cur_mut().alloc_reg();
                self.compile_expr_into(thr.argument(self.ast), dst)?;
                self.cur_mut().emit(Instr::Throw { val: dst });
                self.cur_mut().next_reg = save;
                Ok(())
            }
            StmtData::TryStatement(try_stmt) => self.compile_try(try_stmt),
            _ => Err(CompileError {
                message: "Unsupported statement syntax in SJE v1".to_owned(),
            }),
        }
    }

    fn compile_decl(&mut self, decl: Decl<B>) -> Result<(), CompileError> {
        match self.ast.decl_data(decl) {
            DeclData::VariableDeclaration(var_decl) => self.compile_var_decl(var_decl),
            DeclData::Function(func) => {
                let proto_id = self.compile_function_into(func, None, false)?;
                if let Some(id) = func.id(self.ast) {
                    let name = self.ast.get_utf8(id.name(self.ast)).to_owned();
                    let sym = self.semantic.symbol_of(id.node_id().into_raw());
                    let captured = sym.is_some_and(|s| self.captured_symbols.contains(&s));
                    if self.cur().is_top_level && self.cur().scope_depth == 0 {
                        let tmp = self.cur_mut().alloc_reg();
                        self.cur_mut()
                            .emit(Instr::MakeClosure { dst: tmp, proto_id });
                        let name_id = self.intern_str(&name);
                        self.cur_mut().emit(Instr::SetGlobal {
                            name: name_id,
                            src: tmp,
                        });
                        self.cur_mut().next_reg = tmp;
                    } else {
                        let storage = self.cur_mut().declare_local(name, captured);
                        let tmp = self.cur_mut().alloc_reg();
                        self.cur_mut()
                            .emit(Instr::MakeClosure { dst: tmp, proto_id });
                        self.emit_store_storage(storage, tmp);
                        self.cur_mut().next_reg = tmp;
                    }
                }
                Ok(())
            }
            DeclData::Class(cls) => {
                let save = self.cur().next_reg;
                let dst = self.cur_mut().alloc_reg();
                let name = self.compile_class_into(cls, dst)?;
                if let Some(name) = name {
                    if self.cur().is_top_level && self.cur().scope_depth == 0 {
                        let name_id = self.intern_str(&name);
                        self.cur_mut().emit(Instr::SetGlobal {
                            name: name_id,
                            src: dst,
                        });
                    } else {
                        let sym = cls
                            .id(self.ast)
                            .and_then(|id| self.semantic.symbol_of(id.node_id().into_raw()));
                        let captured = sym.is_some_and(|s| self.captured_symbols.contains(&s));
                        let storage = self.cur_mut().declare_local(name, captured);
                        self.emit_store_storage(storage, dst);
                    }
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn emit_store_storage(&mut self, storage: VarStorage, src: u16) {
        match storage {
            VarStorage::LocalReg(r) => {
                if r != src {
                    self.cur_mut().emit(Instr::Move { dst: r, src });
                }
            }
            VarStorage::LocalCell(slot) => {
                self.cur_mut().emit(Instr::SetLocalCell { slot, src });
            }
            VarStorage::Upvalue(idx) => {
                self.cur_mut().emit(Instr::SetUpval { idx, src });
            }
        }
    }

    fn compile_var_decl(&mut self, var_decl: VariableDeclaration<B>) -> Result<(), CompileError> {
        let is_global_top = self.cur().is_top_level && self.cur().scope_depth == 0;
        let declarators: Vec<VariableDeclarator<B>> = var_decl
            .declarators(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();

        for decl in declarators {
            let pat = decl.id(self.ast);
            let init = decl.init(self.ast);

            // Fast path for simple `let x = expr;`
            if let BindingPatternData::BindingIdentifier(ident) = self.ast.binding_pattern_data(pat)
            {
                let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
                let sym = self.semantic.symbol_of(ident.node_id().into_raw());
                if is_global_top {
                    let save = self.cur().next_reg;
                    let tmp = self.cur_mut().alloc_reg();
                    if let Some(expr) = init {
                        self.compile_expr_into(expr, tmp)?;
                    } else {
                        self.cur_mut().emit(Instr::LoadUndef { dst: tmp });
                    }
                    let name_id = self.intern_str(&name);
                    self.cur_mut().emit(Instr::SetGlobal {
                        name: name_id,
                        src: tmp,
                    });
                    self.cur_mut().next_reg = save;
                } else {
                    let captured = sym.is_some_and(|s| self.captured_symbols.contains(&s));
                    let storage = self.cur_mut().declare_local(name, captured);
                    match storage {
                        VarStorage::LocalReg(r) => {
                            if let Some(expr) = init {
                                self.compile_expr_into(expr, r)?;
                            } else {
                                self.cur_mut().emit(Instr::LoadUndef { dst: r });
                            }
                        }
                        VarStorage::LocalCell(slot) => {
                            let save = self.cur().next_reg;
                            let tmp = self.cur_mut().alloc_reg();
                            if let Some(expr) = init {
                                self.compile_expr_into(expr, tmp)?;
                            } else {
                                self.cur_mut().emit(Instr::LoadUndef { dst: tmp });
                            }
                            self.cur_mut().emit(Instr::SetLocalCell { slot, src: tmp });
                            self.cur_mut().next_reg = save;
                        }
                        VarStorage::Upvalue(_) => unreachable!(),
                    }
                }
                continue;
            }

            // Destructuring binding pattern
            let save = self.cur().next_reg;
            let val_reg = self.cur_mut().alloc_reg();
            if let Some(expr) = init {
                self.compile_expr_into(expr, val_reg)?;
            } else {
                self.cur_mut().emit(Instr::LoadUndef { dst: val_reg });
            }
            self.bind_pattern(pat, val_reg, is_global_top, true)?;
            self.cur_mut().next_reg = save;
        }
        Ok(())
    }

    fn bind_pattern(
        &mut self,
        pat: BindingPattern<B>,
        val_reg: u16,
        is_global_top: bool,
        declare: bool,
    ) -> Result<(), CompileError> {
        match self.ast.binding_pattern_data(pat) {
            BindingPatternData::BindingIdentifier(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
                if declare {
                    if is_global_top {
                        let name_id = self.intern_str(&name);
                        self.cur_mut().emit(Instr::SetGlobal {
                            name: name_id,
                            src: val_reg,
                        });
                    } else {
                        let sym = self.semantic.symbol_of(ident.node_id().into_raw());
                        let captured = sym.is_some_and(|s| self.captured_symbols.contains(&s));
                        let storage = self.cur_mut().declare_local(name, captured);
                        self.emit_store_storage(storage, val_reg);
                    }
                } else {
                    self.emit_store_var(&name, val_reg);
                }
                Ok(())
            }
            BindingPatternData::AssignmentPattern(assign) => {
                let save = self.cur().next_reg;
                let resolved = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::Move {
                    dst: resolved,
                    src: val_reg,
                });
                let undef_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::LoadUndef { dst: undef_reg });
                let eq_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::StrictEq {
                    dst: eq_reg,
                    lhs: resolved,
                    rhs: undef_reg,
                });
                let skip = self.cur_mut().emit(Instr::JumpIfFalse {
                    cond: eq_reg,
                    target: 0,
                });
                self.compile_expr_into(assign.right(self.ast), resolved)?;
                let after = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, after);
                self.bind_pattern(assign.left(self.ast), resolved, is_global_top, declare)?;
                self.cur_mut().next_reg = save;
                Ok(())
            }
            BindingPatternData::ArrayPattern(arr_pat) => {
                let elements: Vec<Option<BindingPattern<B>>> = arr_pat
                    .elements(self.ast)
                    .iter()
                    .map(|id| self.ast.get_node_in_sub_range(id))
                    .collect();
                for (i, elem) in elements.iter().enumerate() {
                    if let Some(sub_pat) = elem {
                        let save = self.cur().next_reg;
                        let idx_reg = self.cur_mut().alloc_reg();
                        let item_reg = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::LoadInt {
                            dst: idx_reg,
                            imm: i as i32,
                        });
                        self.cur_mut().emit(Instr::GetElem {
                            dst: item_reg,
                            obj: val_reg,
                            key: idx_reg,
                        });
                        self.bind_pattern(*sub_pat, item_reg, is_global_top, declare)?;
                        self.cur_mut().next_reg = save;
                    }
                }
                if let Some(rest) = arr_pat.rest(self.ast) {
                    let save = self.cur().next_reg;
                    let arg_reg = self.cur_mut().alloc_reg();
                    let rest_reg = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::LoadInt {
                        dst: arg_reg,
                        imm: elements.len() as i32,
                    });
                    let slice_key = self.intern_str("slice");
                    let ic = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::CallMethod {
                        dst: rest_reg,
                        obj: val_reg,
                        key: slice_key,
                        args_start: arg_reg,
                        argc: 1,
                        ic,
                    });
                    self.bind_pattern(rest.argument(self.ast), rest_reg, is_global_top, declare)?;
                    self.cur_mut().next_reg = save;
                }
                Ok(())
            }
            BindingPatternData::ObjectPattern(obj_pat) => {
                let props: Vec<BindingProperty<B>> = obj_pat
                    .properties(self.ast)
                    .iter()
                    .map(|id| self.ast.get_node_in_sub_range(id))
                    .collect();
                for prop in props {
                    let save = self.cur().next_reg;
                    let item_reg = self.cur_mut().alloc_reg();
                    if prop.computed(self.ast) {
                        let key_reg = self.cur_mut().alloc_reg();
                        self.compile_property_key_expr(prop.key(self.ast), key_reg)?;
                        self.cur_mut().emit(Instr::GetElem {
                            dst: item_reg,
                            obj: val_reg,
                            key: key_reg,
                        });
                    } else if let Some(key_str) = self.static_property_key_name(prop.key(self.ast))
                    {
                        let key_id = self.intern_str(&key_str);
                        let ic = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(Instr::GetProp {
                            dst: item_reg,
                            obj: val_reg,
                            key: key_id,
                            ic,
                        });
                    } else {
                        let key_reg = self.cur_mut().alloc_reg();
                        self.compile_property_key_expr(prop.key(self.ast), key_reg)?;
                        self.cur_mut().emit(Instr::GetElem {
                            dst: item_reg,
                            obj: val_reg,
                            key: key_reg,
                        });
                    }
                    self.bind_pattern(prop.value(self.ast), item_reg, is_global_top, declare)?;
                    self.cur_mut().next_reg = save;
                }
                Ok(())
            }
            BindingPatternData::SimpleAssignmentTarget(target) => {
                self.store_simple_target(target, val_reg)
            }
            _ => Ok(()),
        }
    }

    fn compile_while(
        &mut self,
        w: WhileStatement<B>,
        label: Option<String>,
    ) -> Result<(), CompileError> {
        let loop_start = self.cur().current_pc();
        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
        });

        let save = self.cur().next_reg;
        let cond_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(w.test(self.ast), cond_reg)?;
        let exit_jump = self.cur_mut().emit(Instr::JumpIfFalse {
            cond: cond_reg,
            target: 0,
        });
        self.cur_mut().next_reg = save;

        self.compile_stmt(w.body(self.ast))?;
        self.cur_mut().emit(Instr::Jump { target: loop_start });

        let loop_end = self.cur().current_pc();
        self.cur_mut().patch_jump(exit_jump, loop_end);
        let ctx = self.cur_mut().loops.pop().unwrap();
        for jp in ctx.continue_jumps {
            self.cur_mut().patch_jump(jp, loop_start);
        }
        for jp in ctx.break_jumps {
            self.cur_mut().patch_jump(jp, loop_end);
        }
        Ok(())
    }

    fn compile_do_while(
        &mut self,
        dw: DoWhileStatement<B>,
        label: Option<String>,
    ) -> Result<(), CompileError> {
        let loop_start = self.cur().current_pc();
        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
        });

        self.compile_stmt(dw.body(self.ast))?;
        let cond_pc = self.cur().current_pc();
        let save = self.cur().next_reg;
        let cond_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(dw.test(self.ast), cond_reg)?;
        self.cur_mut().emit(Instr::JumpIfTrue {
            cond: cond_reg,
            target: loop_start,
        });
        self.cur_mut().next_reg = save;

        let loop_end = self.cur().current_pc();
        let ctx = self.cur_mut().loops.pop().unwrap();
        for jp in ctx.continue_jumps {
            self.cur_mut().patch_jump(jp, cond_pc);
        }
        for jp in ctx.break_jumps {
            self.cur_mut().patch_jump(jp, loop_end);
        }
        Ok(())
    }

    fn compile_for(
        &mut self,
        f: ForStatement<B>,
        label: Option<String>,
    ) -> Result<(), CompileError> {
        self.enter_scope();
        if let Some(init) = f.init(self.ast) {
            match self.ast.for_statement_init_data(init) {
                ForStatementInitData::VariableDeclaration(vd) => self.compile_var_decl(vd)?,
                ForStatementInitData::Expr(e) => {
                    let save = self.cur().next_reg;
                    let tmp = self.cur_mut().alloc_reg();
                    self.compile_expr_into(e, tmp)?;
                    self.cur_mut().next_reg = save;
                }
            }
        }

        let test_pc = self.cur().current_pc();
        let exit_jump = if let Some(test) = f.test(self.ast) {
            let save = self.cur().next_reg;
            let cond_reg = self.cur_mut().alloc_reg();
            self.compile_expr_into(test, cond_reg)?;
            let jp = self.cur_mut().emit(Instr::JumpIfFalse {
                cond: cond_reg,
                target: 0,
            });
            self.cur_mut().next_reg = save;
            Some(jp)
        } else {
            None
        };

        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
        });

        self.compile_stmt(f.body(self.ast))?;

        let update_pc = self.cur().current_pc();
        if let Some(update) = f.update(self.ast) {
            let save = self.cur().next_reg;
            let tmp = self.cur_mut().alloc_reg();
            self.compile_expr_into(update, tmp)?;
            self.cur_mut().next_reg = save;
        }
        self.cur_mut().emit(Instr::Jump { target: test_pc });

        let loop_end = self.cur().current_pc();
        if let Some(jp) = exit_jump {
            self.cur_mut().patch_jump(jp, loop_end);
        }
        let ctx = self.cur_mut().loops.pop().unwrap();
        for jp in ctx.continue_jumps {
            self.cur_mut().patch_jump(jp, update_pc);
        }
        for jp in ctx.break_jumps {
            self.cur_mut().patch_jump(jp, loop_end);
        }
        self.leave_scope();
        Ok(())
    }

    fn compile_for_of(
        &mut self,
        fof: ForOfStatement<B>,
        label: Option<String>,
    ) -> Result<(), CompileError> {
        self.enter_scope();
        let iter_reg = self.cur_mut().alloc_reg();
        let idx_reg = self.cur_mut().alloc_reg();
        let len_reg = self.cur_mut().alloc_reg();
        let item_reg = self.cur_mut().alloc_reg();

        self.compile_expr_into(fof.right(self.ast), iter_reg)?;
        self.cur_mut().emit(Instr::LoadInt {
            dst: idx_reg,
            imm: 0,
        });
        let len_key = self.intern_str("length");
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: len_reg,
            obj: iter_reg,
            key: len_key,
            ic,
        });

        let test_pc = self.cur().current_pc();
        let exit_jump = self.cur_mut().emit(Instr::LtJumpFalse {
            lhs: idx_reg,
            rhs: len_reg,
            target: 0,
        });
        self.cur_mut().emit(Instr::GetElem {
            dst: item_reg,
            obj: iter_reg,
            key: idx_reg,
        });

        self.bind_for_left(fof.left(self.ast), item_reg)?;

        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
        });
        self.compile_stmt(fof.body(self.ast))?;

        let update_pc = self.cur().current_pc();
        self.cur_mut().emit(Instr::Inc { reg: idx_reg });
        self.cur_mut().emit(Instr::Jump { target: test_pc });

        let loop_end = self.cur().current_pc();
        self.cur_mut().patch_jump(exit_jump, loop_end);
        let ctx = self.cur_mut().loops.pop().unwrap();
        for jp in ctx.continue_jumps {
            self.cur_mut().patch_jump(jp, update_pc);
        }
        for jp in ctx.break_jumps {
            self.cur_mut().patch_jump(jp, loop_end);
        }
        self.leave_scope();
        Ok(())
    }

    fn compile_for_in(
        &mut self,
        fin: ForInStatement<B>,
        label: Option<String>,
    ) -> Result<(), CompileError> {
        self.enter_scope();
        let obj_reg = self.cur_mut().alloc_reg();
        let keys_reg = self.cur_mut().alloc_reg();
        let idx_reg = self.cur_mut().alloc_reg();
        let len_reg = self.cur_mut().alloc_reg();
        let item_reg = self.cur_mut().alloc_reg();

        self.compile_expr_into(fin.right(self.ast), obj_reg)?;
        self.cur_mut().emit(Instr::ObjectKeys {
            dst: keys_reg,
            obj: obj_reg,
        });
        self.cur_mut().emit(Instr::LoadInt {
            dst: idx_reg,
            imm: 0,
        });
        let len_key = self.intern_str("length");
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: len_reg,
            obj: keys_reg,
            key: len_key,
            ic,
        });

        let test_pc = self.cur().current_pc();
        let exit_jump = self.cur_mut().emit(Instr::LtJumpFalse {
            lhs: idx_reg,
            rhs: len_reg,
            target: 0,
        });
        self.cur_mut().emit(Instr::GetElem {
            dst: item_reg,
            obj: keys_reg,
            key: idx_reg,
        });

        self.bind_for_left(fin.left(self.ast), item_reg)?;

        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
        });
        self.compile_stmt(fin.body(self.ast))?;

        let update_pc = self.cur().current_pc();
        self.cur_mut().emit(Instr::Inc { reg: idx_reg });
        self.cur_mut().emit(Instr::Jump { target: test_pc });

        let loop_end = self.cur().current_pc();
        self.cur_mut().patch_jump(exit_jump, loop_end);
        let ctx = self.cur_mut().loops.pop().unwrap();
        for jp in ctx.continue_jumps {
            self.cur_mut().patch_jump(jp, update_pc);
        }
        for jp in ctx.break_jumps {
            self.cur_mut().patch_jump(jp, loop_end);
        }
        self.leave_scope();
        Ok(())
    }

    fn bind_for_left(
        &mut self,
        left: ForStatementLeft<B>,
        val_reg: u16,
    ) -> Result<(), CompileError> {
        match self.ast.for_statement_left_data(left) {
            ForStatementLeftData::VariableDeclaration(vd) => {
                if let Some(first) = vd.declarators(self.ast).iter().next() {
                    let decl = self.ast.get_node_in_sub_range(first);
                    self.bind_pattern(decl.id(self.ast), val_reg, false, true)?;
                }
                Ok(())
            }
            ForStatementLeftData::AssignmentTarget(target) => {
                self.store_assignment_target(target, val_reg)
            }
        }
    }

    fn compile_switch(
        &mut self,
        sw: SwitchStatement<B>,
        label: Option<String>,
    ) -> Result<(), CompileError> {
        let save = self.cur().next_reg;
        let disc_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(sw.discriminant(self.ast), disc_reg)?;

        let cases: Vec<SwitchCase<B>> = sw
            .cases(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();

        let mut case_jumps: Vec<(usize, usize)> = Vec::new();
        let mut default_idx: Option<usize> = None;

        for (i, &case) in cases.iter().enumerate() {
            if let Some(test) = case.test(self.ast) {
                let test_reg = self.cur_mut().alloc_reg();
                let eq_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(test, test_reg)?;
                self.cur_mut().emit(Instr::StrictEq {
                    dst: eq_reg,
                    lhs: disc_reg,
                    rhs: test_reg,
                });
                let jp = self.cur_mut().emit(Instr::JumpIfTrue {
                    cond: eq_reg,
                    target: 0,
                });
                case_jumps.push((i, jp));
                self.cur_mut().next_reg = disc_reg + 1;
            } else {
                default_idx = Some(i);
            }
        }
        let default_jump = self.cur_mut().emit(Instr::Jump { target: 0 });

        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: true,
        });

        let mut case_pcs = vec![0u32; cases.len()];
        for (i, &case) in cases.iter().enumerate() {
            case_pcs[i] = self.cur().current_pc();
            let stmts: Vec<Stmt<B>> = case
                .consequent(self.ast)
                .iter()
                .map(|id| self.ast.get_node_in_sub_range(id))
                .collect();
            for s in stmts {
                self.compile_stmt(s)?;
            }
        }

        let end_pc = self.cur().current_pc();
        for (idx, jp) in case_jumps {
            self.cur_mut().patch_jump(jp, case_pcs[idx]);
        }
        if let Some(didx) = default_idx {
            self.cur_mut().patch_jump(default_jump, case_pcs[didx]);
        } else {
            self.cur_mut().patch_jump(default_jump, end_pc);
        }

        let ctx = self.cur_mut().loops.pop().unwrap();
        for jp in ctx.break_jumps {
            self.cur_mut().patch_jump(jp, end_pc);
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn compile_try(&mut self, try_stmt: TryStatement<B>) -> Result<(), CompileError> {
        let handler = try_stmt.handler(self.ast);
        let finalizer = try_stmt.finalizer(self.ast);

        let try_start = self.cur().current_pc();
        self.enter_scope();
        let block_stmts: Vec<Stmt<B>> = try_stmt
            .block(self.ast)
            .body(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();
        for s in block_stmts {
            self.compile_stmt(s)?;
        }
        self.leave_scope();
        let try_end = self.cur().current_pc();

        if let Some(catch) = handler {
            let jump_after_catch = self.cur_mut().emit(Instr::Jump { target: 0 });
            let catch_pc = self.cur().current_pc();
            let catch_reg = self.cur_mut().alloc_reg();

            self.cur_mut().handlers.push(ExceptionHandler {
                try_start,
                try_end,
                catch_pc,
                catch_reg,
            });

            self.enter_scope();
            if let Some(param) = catch.param(self.ast) {
                self.bind_pattern(param, catch_reg, false, true)?;
            }
            let catch_stmts: Vec<Stmt<B>> = catch
                .body(self.ast)
                .body(self.ast)
                .iter()
                .map(|id| self.ast.get_node_in_sub_range(id))
                .collect();
            for s in catch_stmts {
                self.compile_stmt(s)?;
            }
            self.leave_scope();

            let after_catch = self.cur().current_pc();
            self.cur_mut().patch_jump(jump_after_catch, after_catch);
        }

        if let Some(fin) = finalizer {
            self.enter_scope();
            let fin_stmts: Vec<Stmt<B>> = fin
                .body(self.ast)
                .iter()
                .map(|id| self.ast.get_node_in_sub_range(id))
                .collect();
            for s in fin_stmts {
                self.compile_stmt(s)?;
            }
            self.leave_scope();
        }
        Ok(())
    }

    fn compile_function_into(
        &mut self,
        func: Function<B>,
        reserved_proto_id: Option<u32>,
        is_arrow: bool,
    ) -> Result<u32, CompileError> {
        let proto_id = match reserved_proto_id {
            Some(id) => id,
            None => {
                let id = self.functions.len() as u32;
                self.functions.push(None);
                id
            }
        };

        let name = func
            .id(self.ast)
            .map(|id| self.ast.get_utf8(id.name(self.ast)).to_owned())
            .unwrap_or_else(|| "<anonymous>".to_owned());
        let name_str = self.intern_str(&name);

        let params = func.params(self.ast);
        self.compile_callable_body(
            proto_id,
            name_str,
            params,
            func.body(self.ast),
            None,
            is_arrow,
        )?;
        Ok(proto_id)
    }

    fn compile_arrow_into(
        &mut self,
        arrow: ArrowFunctionExpression<B>,
    ) -> Result<u32, CompileError> {
        let proto_id = self.functions.len() as u32;
        self.functions.push(None);
        let name_str = self.intern_str("<arrow>");
        let params = arrow.params(self.ast);
        match self.ast.arrow_function_body_data(arrow.body(self.ast)) {
            ArrowFunctionBodyData::FunctionBody(body) => {
                self.compile_callable_body(proto_id, name_str, params, body, None, true)?;
            }
            ArrowFunctionBodyData::Expr(expr) => {
                self.compile_callable_body_expr(proto_id, name_str, params, expr, true)?;
            }
        }
        Ok(proto_id)
    }

    fn compile_callable_body(
        &mut self,
        proto_id: u32,
        name_str: u32,
        params: FormalParameters<B>,
        body: FunctionBody<B>,
        _expr_body: Option<Expr<B>>,
        is_arrow: bool,
    ) -> Result<(), CompileError> {
        let items: Vec<FormalParameterItem<B>> = params
            .items(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();
        let rest = params.rest(self.ast);
        let arity = items.len() as u16;
        let has_rest = rest.is_some();

        let builder = FunctionBuilder::new(name_str, arity, has_rest, is_arrow, false);
        self.fn_stack.push(builder);

        self.bind_formal_params(&items, rest)?;

        // Hoist inner function declarations
        let stmts: Vec<Stmt<B>> = body
            .body(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();

        let mut hoisted = Vec::new();
        for &stmt in &stmts {
            if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
                && let DeclData::Function(f) = self.ast.decl_data(decl)
                && let Some(id) = f.id(self.ast)
            {
                let fname = self.ast.get_utf8(id.name(self.ast)).to_owned();
                let sym = self.semantic.symbol_of(id.node_id().into_raw());
                let captured = sym.is_some_and(|s| self.captured_symbols.contains(&s));
                let storage = self.cur_mut().declare_local(fname, captured);
                let inner_id = self.functions.len() as u32;
                self.functions.push(None);
                hoisted.push((f, inner_id, storage));
            }
        }
        for (f, inner_id, storage) in hoisted {
            self.compile_function_into(f, Some(inner_id), false)?;
            let tmp = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::MakeClosure {
                dst: tmp,
                proto_id: inner_id,
            });
            self.emit_store_storage(storage, tmp);
            self.cur_mut().next_reg = tmp;
        }

        for &stmt in &stmts {
            if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
                && matches!(self.ast.decl_data(decl), DeclData::Function(_))
            {
                continue;
            }
            self.compile_stmt(stmt)?;
        }

        let undef = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::LoadUndef { dst: undef });
        self.cur_mut().emit(Instr::Return { val: undef });

        let proto = self.fn_stack.pop().unwrap().finish();
        self.functions[proto_id as usize] = Some(proto);
        Ok(())
    }

    fn compile_callable_body_expr(
        &mut self,
        proto_id: u32,
        name_str: u32,
        params: FormalParameters<B>,
        expr: Expr<B>,
        is_arrow: bool,
    ) -> Result<(), CompileError> {
        let items: Vec<FormalParameterItem<B>> = params
            .items(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();
        let rest = params.rest(self.ast);
        let arity = items.len() as u16;
        let has_rest = rest.is_some();

        let builder = FunctionBuilder::new(name_str, arity, has_rest, is_arrow, false);
        self.fn_stack.push(builder);

        self.bind_formal_params(&items, rest)?;

        let dst = self.cur_mut().alloc_reg();
        self.compile_expr_into(expr, dst)?;
        self.cur_mut().emit(Instr::Return { val: dst });

        let proto = self.fn_stack.pop().unwrap().finish();
        self.functions[proto_id as usize] = Some(proto);
        Ok(())
    }

    fn bind_formal_params(
        &mut self,
        items: &[FormalParameterItem<B>],
        rest: Option<FormalParameterRest<B>>,
    ) -> Result<(), CompileError> {
        for (i, &item) in items.iter().enumerate() {
            let param_reg = i as u16;
            let FormalParameterItemData::FormalParameter(fp) =
                self.ast.formal_parameter_item_data(item)
            else {
                continue;
            };

            if let Some(init) = fp.initializer(self.ast) {
                let save = self.cur().next_reg;
                let undef_reg = self.cur_mut().alloc_reg();
                let eq_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::LoadUndef { dst: undef_reg });
                self.cur_mut().emit(Instr::StrictEq {
                    dst: eq_reg,
                    lhs: param_reg,
                    rhs: undef_reg,
                });
                let skip = self.cur_mut().emit(Instr::JumpIfFalse {
                    cond: eq_reg,
                    target: 0,
                });
                self.compile_expr_into(init, param_reg)?;
                let after = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, after);
                self.cur_mut().next_reg = save;
            }

            self.bind_formal_param_pattern(fp.pattern(self.ast), param_reg)?;
        }

        if let Some(rest_param) = rest {
            let rest_reg = items.len() as u16;
            self.bind_formal_param_pattern(rest_param.argument(self.ast), rest_reg)?;
        }
        Ok(())
    }

    fn bind_formal_param_pattern(
        &mut self,
        pat: FormalParameterPattern<B>,
        param_reg: u16,
    ) -> Result<(), CompileError> {
        match self.ast.formal_parameter_pattern_data(pat) {
            FormalParameterPatternData::BindingIdentifier(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
                let sym = self.semantic.symbol_of(ident.node_id().into_raw());
                let captured = sym.is_some_and(|s| self.captured_symbols.contains(&s));
                if captured {
                    let slot = self.cur().num_local_cells;
                    self.cur_mut().num_local_cells += 1;
                    self.cur_mut().captured_params.push((param_reg, slot));
                    self.cur_mut().locals.push(LocalBinding {
                        name,
                        storage: VarStorage::LocalCell(slot),
                        scope_depth: 0,
                    });
                } else {
                    self.cur_mut().locals.push(LocalBinding {
                        name,
                        storage: VarStorage::LocalReg(param_reg),
                        scope_depth: 0,
                    });
                }
                Ok(())
            }
            FormalParameterPatternData::ArrayPattern(ap) => {
                let bp = unsafe { BindingPattern::from_node_id_unchecked(ap.node_id()) };
                self.bind_pattern(bp, param_reg, false, true)
            }
            FormalParameterPatternData::ObjectPattern(op) => {
                let bp = unsafe { BindingPattern::from_node_id_unchecked(op.node_id()) };
                self.bind_pattern(bp, param_reg, false, true)
            }
        }
    }

    fn compile_class_into(
        &mut self,
        cls: Class<B>,
        dst: u16,
    ) -> Result<Option<String>, CompileError> {
        let name = cls
            .id(self.ast)
            .map(|id| self.ast.get_utf8(id.name(self.ast)).to_owned());

        let elements: Vec<ClassElement<B>> = cls
            .body(self.ast)
            .body(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();

        // Find explicit constructor or synthesize a default empty constructor.
        let mut ctor_proto_id = None;
        let mut methods = Vec::new();
        for &elem in &elements {
            if let ClassElementData::MethodDefinition(md) = self.ast.class_element_data(elem) {
                if md.kind(self.ast) == MethodDefinitionKind::Constructor {
                    ctor_proto_id =
                        Some(self.compile_function_into(md.value(self.ast), None, false)?);
                } else {
                    methods.push(md);
                }
            }
        }

        let ctor_proto_id = match ctor_proto_id {
            Some(id) => id,
            None => {
                let id = self.functions.len() as u32;
                let cname = self.intern_str(name.as_deref().unwrap_or("<class>"));
                let mut fb = FunctionBuilder::new(cname, 0, false, false, false);
                let r = fb.alloc_reg();
                fb.emit(Instr::LoadUndef { dst: r });
                fb.emit(Instr::Return { val: r });
                self.functions.push(Some(fb.finish()));
                id
            }
        };

        self.cur_mut().emit(Instr::MakeClosure {
            dst,
            proto_id: ctor_proto_id,
        });

        let save = self.cur().next_reg;
        let proto_reg = self.cur_mut().alloc_reg();
        let proto_key = self.intern_str("prototype");
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: proto_reg,
            obj: dst,
            key: proto_key,
            ic,
        });

        if let Some(super_cls) = cls.super_class(self.ast) {
            let super_reg = self.cur_mut().alloc_reg();
            let super_proto_reg = self.cur_mut().alloc_reg();
            self.compile_expr_into(super_cls, super_reg)?;
            let ic2 = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::GetProp {
                dst: super_proto_reg,
                obj: super_reg,
                key: proto_key,
                ic: ic2,
            });
            self.cur_mut().emit(Instr::SetProto {
                obj: proto_reg,
                proto: super_proto_reg,
            });
        }

        for md in methods {
            let method_proto = self.compile_function_into(md.value(self.ast), None, false)?;
            let fn_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::MakeClosure {
                dst: fn_reg,
                proto_id: method_proto,
            });
            let target_obj = if md.r#static(self.ast) {
                dst
            } else {
                proto_reg
            };
            if md.computed(self.ast) {
                let key_reg = self.cur_mut().alloc_reg();
                self.compile_property_key_expr(md.key(self.ast), key_reg)?;
                self.cur_mut().emit(Instr::SetElem {
                    obj: target_obj,
                    key: key_reg,
                    val: fn_reg,
                });
            } else if let Some(mname) = self.static_property_key_name(md.key(self.ast)) {
                let key_id = self.intern_str(&mname);
                let mic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(Instr::SetProp {
                    obj: target_obj,
                    key: key_id,
                    val: fn_reg,
                    ic: mic,
                });
            }
            self.cur_mut().next_reg = proto_reg + 1;
        }

        self.cur_mut().next_reg = save;
        Ok(name)
    }

    fn compile_expr_into(&mut self, expr: Expr<B>, dst: u16) -> Result<(), CompileError> {
        match self.ast.expr_data(expr) {
            ExprData::ParenthesizedExpression(p) => {
                self.compile_expr_into(p.expression(self.ast), dst)
            }
            ExprData::NumericLiteral(num) => {
                let v = num.value(self.ast);
                let i = v as i32;
                if (i as f64) == v && !(i == 0 && v.is_sign_negative()) {
                    self.cur_mut().emit(Instr::LoadInt { dst, imm: i });
                } else {
                    let idx = self.add_const(ConstValue::Float(v));
                    self.cur_mut().emit(Instr::LoadConst { dst, idx });
                }
                Ok(())
            }
            ExprData::BigIntLiteral(bi) => {
                let val = bi
                    .value(self.ast)
                    .ok_or_else(|| CompileError {
                        message: "SyntaxError: Invalid BigInt literal".to_owned(),
                    })?
                    .to_string();
                let str_id = self.intern_str(&val);
                let idx = self.add_const(ConstValue::BigInt(str_id));
                self.cur_mut().emit(Instr::LoadConst { dst, idx });
                Ok(())
            }
            ExprData::StringLiteral(s) => {
                let text = self.ast.get_wtf8(s.value(self.ast)).to_string_lossy();
                let str_id = self.intern_str(&text);
                let idx = self.add_const(ConstValue::Str(str_id));
                self.cur_mut().emit(Instr::LoadConst { dst, idx });
                Ok(())
            }
            ExprData::BooleanLiteral(b) => {
                if b.value(self.ast) {
                    self.cur_mut().emit(Instr::LoadTrue { dst });
                } else {
                    self.cur_mut().emit(Instr::LoadFalse { dst });
                }
                Ok(())
            }
            ExprData::NullLiteral(_) => {
                self.cur_mut().emit(Instr::LoadNull { dst });
                Ok(())
            }
            ExprData::ThisExpression(_) => {
                self.cur_mut().emit(Instr::LoadThis { dst });
                Ok(())
            }
            ExprData::IdentifierReference(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
                if name == "undefined" && self.resolve_variable("undefined").is_none() {
                    self.cur_mut().emit(Instr::LoadUndef { dst });
                } else {
                    self.emit_load_var(dst, &name);
                }
                Ok(())
            }
            ExprData::TemplateLiteral(tpl) => {
                let quasis: Vec<TemplateElement<B>> = tpl
                    .quasis(self.ast)
                    .iter()
                    .map(|id| self.ast.get_node_in_sub_range(id))
                    .collect();
                let exprs: Vec<Expr<B>> = tpl
                    .expressions(self.ast)
                    .iter()
                    .map(|id| self.ast.get_node_in_sub_range(id))
                    .collect();

                let first_text = self
                    .ast
                    .get_wtf8(quasis[0].cooked(self.ast))
                    .to_string_lossy()
                    .into_owned();
                let first_sid = self.intern_str(&first_text);
                let first_cid = self.add_const(ConstValue::Str(first_sid));
                self.cur_mut().emit(Instr::LoadConst {
                    dst,
                    idx: first_cid,
                });

                let save = self.cur().next_reg;
                let tmp = self.cur_mut().alloc_reg();
                for (i, &e) in exprs.iter().enumerate() {
                    self.compile_expr_into(e, tmp)?;
                    self.cur_mut().emit(Instr::ToString { dst: tmp, src: tmp });
                    self.cur_mut().emit(Instr::Add {
                        dst,
                        lhs: dst,
                        rhs: tmp,
                    });
                    let qtext = self
                        .ast
                        .get_wtf8(quasis[i + 1].cooked(self.ast))
                        .to_string_lossy()
                        .into_owned();
                    if !qtext.is_empty() {
                        let qsid = self.intern_str(&qtext);
                        let qcid = self.add_const(ConstValue::Str(qsid));
                        self.cur_mut().emit(Instr::LoadConst {
                            dst: tmp,
                            idx: qcid,
                        });
                        self.cur_mut().emit(Instr::Add {
                            dst,
                            lhs: dst,
                            rhs: tmp,
                        });
                    }
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            ExprData::UnaryExpression(un) => {
                let op = un.operator(self.ast);
                let arg = un.argument(self.ast);
                match op {
                    UnaryOperator::Void => {
                        let save = self.cur().next_reg;
                        let tmp = self.cur_mut().alloc_reg();
                        self.compile_expr_into(arg, tmp)?;
                        self.cur_mut().next_reg = save;
                        self.cur_mut().emit(Instr::LoadUndef { dst });
                        Ok(())
                    }
                    UnaryOperator::Delete => {
                        if let ExprData::MemberExpression(mem) = self.ast.expr_data(arg) {
                            let save = self.cur().next_reg;
                            let obj_reg = self.cur_mut().alloc_reg();
                            let key_reg = self.cur_mut().alloc_reg();
                            self.compile_expr_into(mem.object(self.ast), obj_reg)?;
                            if mem.computed(self.ast) {
                                self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                            } else if let Some(name) =
                                self.static_property_key_name(mem.property(self.ast))
                            {
                                let sid = self.intern_str(&name);
                                let cid = self.add_const(ConstValue::Str(sid));
                                self.cur_mut().emit(Instr::LoadConst {
                                    dst: key_reg,
                                    idx: cid,
                                });
                            }
                            self.cur_mut().emit(Instr::DeleteElem {
                                dst,
                                obj: obj_reg,
                                key: key_reg,
                            });
                            self.cur_mut().next_reg = save;
                        } else {
                            self.cur_mut().emit(Instr::LoadTrue { dst });
                        }
                        Ok(())
                    }
                    UnaryOperator::Typeof => {
                        // Safe `typeof undeclaredVar` returns "undefined" instead of throwing.
                        self.compile_expr_into(arg, dst)?;
                        self.cur_mut().emit(Instr::TypeOf { dst, src: dst });
                        Ok(())
                    }
                    _ => {
                        // Constant fold negative numeric literals
                        if op == UnaryOperator::Negate
                            && let ExprData::NumericLiteral(num) = self.ast.expr_data(arg)
                        {
                            let v = -num.value(self.ast);
                            let i = v as i32;
                            if (i as f64) == v && !(i == 0 && v.is_sign_negative()) {
                                self.cur_mut().emit(Instr::LoadInt { dst, imm: i });
                            } else {
                                let idx = self.add_const(ConstValue::Float(v));
                                self.cur_mut().emit(Instr::LoadConst { dst, idx });
                            }
                            return Ok(());
                        }
                        self.compile_expr_into(arg, dst)?;
                        let instr = match op {
                            UnaryOperator::Negate => Instr::Neg { dst, src: dst },
                            UnaryOperator::Positive => Instr::ToNumber { dst, src: dst },
                            UnaryOperator::LogicalNot => Instr::Not { dst, src: dst },
                            UnaryOperator::BitwiseNot => Instr::BitNot { dst, src: dst },
                            _ => unreachable!(),
                        };
                        self.cur_mut().emit(instr);
                        Ok(())
                    }
                }
            }
            ExprData::BinaryExpression(bin) => self.compile_binary(bin, dst),
            ExprData::LogicalExpression(log) => {
                let op = log.operator(self.ast);
                self.compile_expr_into(log.left(self.ast), dst)?;
                let skip = match op {
                    LogicalOperator::And => self.cur_mut().emit(Instr::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    }),
                    LogicalOperator::Or => self.cur_mut().emit(Instr::JumpIfTrue {
                        cond: dst,
                        target: 0,
                    }),
                    LogicalOperator::NullishCoalescing => {
                        self.cur_mut().emit(Instr::JumpIfNotNullish {
                            val: dst,
                            target: 0,
                        })
                    }
                };
                self.compile_expr_into(log.right(self.ast), dst)?;
                let after = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, after);
                Ok(())
            }
            ExprData::ConditionalExpression(cond) => {
                let save = self.cur().next_reg;
                let test_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(cond.test(self.ast), test_reg)?;
                let to_alt = self.cur_mut().emit(Instr::JumpIfFalse {
                    cond: test_reg,
                    target: 0,
                });
                self.cur_mut().next_reg = save;
                self.compile_expr_into(cond.consequent(self.ast), dst)?;
                let to_end = self.cur_mut().emit(Instr::Jump { target: 0 });
                let alt_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(to_alt, alt_pc);
                self.compile_expr_into(cond.alternate(self.ast), dst)?;
                let end_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(to_end, end_pc);
                Ok(())
            }
            ExprData::SequenceExpression(seq) => {
                let exprs: Vec<Expr<B>> = seq
                    .expressions(self.ast)
                    .iter()
                    .map(|id| self.ast.get_node_in_sub_range(id))
                    .collect();
                for (i, &e) in exprs.iter().enumerate() {
                    if i + 1 == exprs.len() {
                        self.compile_expr_into(e, dst)?;
                    } else {
                        let save = self.cur().next_reg;
                        let tmp = self.cur_mut().alloc_reg();
                        self.compile_expr_into(e, tmp)?;
                        self.cur_mut().next_reg = save;
                    }
                }
                Ok(())
            }
            ExprData::UpdateExpression(upd) => self.compile_update(upd, dst),
            ExprData::AssignmentExpression(assign) => self.compile_assignment(assign, dst),
            ExprData::MemberExpression(mem) => self.compile_member_get(mem, dst),
            ExprData::ChainExpression(chain) => {
                self.compile_expr_into(chain.expression(self.ast), dst)
            }
            ExprData::CallExpression(call) => self.compile_call(call, dst),
            ExprData::NewExpression(new_expr) => self.compile_new(new_expr, dst),
            ExprData::ArrayExpression(arr) => self.compile_array_literal(arr, dst),
            ExprData::ObjectExpression(obj) => self.compile_object_literal(obj, dst),
            ExprData::Function(func) => {
                let proto_id = self.compile_function_into(func, None, false)?;
                self.cur_mut().emit(Instr::MakeClosure { dst, proto_id });
                Ok(())
            }
            ExprData::ArrowFunctionExpression(arrow) => {
                let proto_id = self.compile_arrow_into(arrow)?;
                self.cur_mut().emit(Instr::MakeClosure { dst, proto_id });
                Ok(())
            }
            ExprData::Class(cls) => {
                self.compile_class_into(cls, dst)?;
                Ok(())
            }
            _ => Err(CompileError {
                message: "Unsupported expression syntax in SJE v1".to_owned(),
            }),
        }
    }

    fn compile_binary(&mut self, bin: BinaryExpression<B>, dst: u16) -> Result<(), CompileError> {
        let op = bin.operator(self.ast);
        let left_expr = bin.left(self.ast);
        let right_expr = bin.right(self.ast);

        // Compile-time numeric constant folding
        if let (ExprData::NumericLiteral(ln), ExprData::NumericLiteral(rn)) = (
            self.ast.expr_data(left_expr),
            self.ast.expr_data(right_expr),
        ) {
            let a = ln.value(self.ast);
            let b = rn.value(self.ast);
            let folded = match op {
                BinaryOperator::Add => Some(a + b),
                BinaryOperator::Subtract => Some(a - b),
                BinaryOperator::Multiply => Some(a * b),
                BinaryOperator::Divide => Some(a / b),
                BinaryOperator::Modulo => Some(a % b),
                BinaryOperator::Exponent => Some(a.powf(b)),
                _ => None,
            };
            if let Some(v) = folded {
                let i = v as i32;
                if (i as f64) == v && !(i == 0 && v.is_sign_negative()) {
                    self.cur_mut().emit(Instr::LoadInt { dst, imm: i });
                } else {
                    let idx = self.add_const(ConstValue::Float(v));
                    self.cur_mut().emit(Instr::LoadConst { dst, idx });
                }
                return Ok(());
            }
        }

        let save = self.cur().next_reg;
        let lhs = self.compile_operand(left_expr)?;
        let rhs = self.compile_operand(right_expr)?;

        let instr = match op {
            BinaryOperator::Add => Instr::Add { dst, lhs, rhs },
            BinaryOperator::Subtract => Instr::Sub { dst, lhs, rhs },
            BinaryOperator::Multiply => Instr::Mul { dst, lhs, rhs },
            BinaryOperator::Divide => Instr::Div { dst, lhs, rhs },
            BinaryOperator::Modulo => Instr::Rem { dst, lhs, rhs },
            BinaryOperator::Exponent => Instr::Pow { dst, lhs, rhs },
            BinaryOperator::BitwiseAnd => Instr::BitAnd { dst, lhs, rhs },
            BinaryOperator::BitwiseOr => Instr::BitOr { dst, lhs, rhs },
            BinaryOperator::BitwiseXor => Instr::BitXor { dst, lhs, rhs },
            BinaryOperator::LeftShift => Instr::Shl { dst, lhs, rhs },
            BinaryOperator::RightShift => Instr::Shr { dst, lhs, rhs },
            BinaryOperator::UnsignedRightShift => Instr::Ushr { dst, lhs, rhs },
            BinaryOperator::StrictEqual => Instr::StrictEq { dst, lhs, rhs },
            BinaryOperator::StrictNotEqual => Instr::StrictNe { dst, lhs, rhs },
            BinaryOperator::Equal => Instr::Eq { dst, lhs, rhs },
            BinaryOperator::NotEqual => Instr::Ne { dst, lhs, rhs },
            BinaryOperator::LessThan => Instr::Lt { dst, lhs, rhs },
            BinaryOperator::LessThanOrEqual => Instr::Le { dst, lhs, rhs },
            BinaryOperator::GreaterThan => Instr::Gt { dst, lhs, rhs },
            BinaryOperator::GreaterThanOrEqual => Instr::Ge { dst, lhs, rhs },
            BinaryOperator::In => Instr::In { dst, lhs, rhs },
            BinaryOperator::Instanceof => Instr::InstanceOf { dst, lhs, rhs },
        };
        self.cur_mut().emit(instr);
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Evaluates `expr` into a register, returning an existing local register
    /// directly with zero copy when `expr` is a non-captured local identifier!
    fn compile_operand(&mut self, expr: Expr<B>) -> Result<u16, CompileError> {
        if let ExprData::IdentifierReference(ident) = self.ast.expr_data(expr) {
            let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
            if let Some(VarStorage::LocalReg(r)) = self.cur().lookup_local(&name) {
                return Ok(r);
            }
        }
        let r = self.cur_mut().alloc_reg();
        self.compile_expr_into(expr, r)?;
        Ok(r)
    }

    fn compile_update(&mut self, upd: UpdateExpression<B>, dst: u16) -> Result<(), CompileError> {
        let is_inc = upd.operator(self.ast) == UpdateOperator::Increment;
        let prefix = upd.prefix(self.ast);
        let arg = upd.argument(self.ast);

        match self.ast.simple_assignment_target_data(arg) {
            SimpleAssignmentTargetData::IdentifierReference(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
                if let Some(VarStorage::LocalReg(r)) = self.cur().lookup_local(&name) {
                    if prefix {
                        self.cur_mut().emit(if is_inc {
                            Instr::Inc { reg: r }
                        } else {
                            Instr::Dec { reg: r }
                        });
                        if dst != r {
                            self.cur_mut().emit(Instr::Move { dst, src: r });
                        }
                    } else {
                        if dst != r {
                            self.cur_mut().emit(Instr::Move { dst, src: r });
                        }
                        self.cur_mut().emit(if is_inc {
                            Instr::Inc { reg: r }
                        } else {
                            Instr::Dec { reg: r }
                        });
                    }
                    return Ok(());
                }

                let save = self.cur().next_reg;
                let cur_val = self.cur_mut().alloc_reg();
                self.emit_load_var(cur_val, &name);
                if !prefix {
                    self.cur_mut().emit(Instr::Move { dst, src: cur_val });
                }
                self.cur_mut().emit(if is_inc {
                    Instr::Inc { reg: cur_val }
                } else {
                    Instr::Dec { reg: cur_val }
                });
                self.emit_store_var(&name, cur_val);
                if prefix {
                    self.cur_mut().emit(Instr::Move { dst, src: cur_val });
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            SimpleAssignmentTargetData::MemberExpression(mem) => {
                let save = self.cur().next_reg;
                let obj_reg = self.cur_mut().alloc_reg();
                let val_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(mem.object(self.ast), obj_reg)?;
                if !mem.computed(self.ast)
                    && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
                {
                    let key_id = self.intern_str(&key_name);
                    let ic1 = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::GetProp {
                        dst: val_reg,
                        obj: obj_reg,
                        key: key_id,
                        ic: ic1,
                    });
                    if !prefix {
                        self.cur_mut().emit(Instr::Move { dst, src: val_reg });
                    }
                    self.cur_mut().emit(if is_inc {
                        Instr::Inc { reg: val_reg }
                    } else {
                        Instr::Dec { reg: val_reg }
                    });
                    let ic2 = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::SetProp {
                        obj: obj_reg,
                        key: key_id,
                        val: val_reg,
                        ic: ic2,
                    });
                    if prefix {
                        self.cur_mut().emit(Instr::Move { dst, src: val_reg });
                    }
                } else {
                    let key_reg = self.cur_mut().alloc_reg();
                    self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                    self.cur_mut().emit(Instr::GetElem {
                        dst: val_reg,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    if !prefix {
                        self.cur_mut().emit(Instr::Move { dst, src: val_reg });
                    }
                    self.cur_mut().emit(if is_inc {
                        Instr::Inc { reg: val_reg }
                    } else {
                        Instr::Dec { reg: val_reg }
                    });
                    self.cur_mut().emit(Instr::SetElem {
                        obj: obj_reg,
                        key: key_reg,
                        val: val_reg,
                    });
                    if prefix {
                        self.cur_mut().emit(Instr::Move { dst, src: val_reg });
                    }
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            _ => Err(CompileError {
                message: "Unsupported update target".to_owned(),
            }),
        }
    }

    fn compile_assignment(
        &mut self,
        assign: AssignmentExpression<B>,
        dst: u16,
    ) -> Result<(), CompileError> {
        let op = assign.operator(self.ast);
        let left = assign.left(self.ast);
        let right = assign.right(self.ast);

        if op == AssignmentOperator::Assign {
            self.compile_expr_into(right, dst)?;
            self.store_assignment_target(left, dst)?;
            return Ok(());
        }

        // Compound assignment (`+=`, `-=`, etc.)
        let AssignmentTargetData::SimpleAssignmentTarget(simple) =
            self.ast.assignment_target_data(left)
        else {
            return Err(CompileError {
                message: "Invalid left-hand side in compound assignment".to_owned(),
            });
        };

        match self.ast.simple_assignment_target_data(simple) {
            SimpleAssignmentTargetData::IdentifierReference(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
                let save = self.cur().next_reg;
                let lhs = if let Some(VarStorage::LocalReg(r)) = self.cur().lookup_local(&name) {
                    r
                } else {
                    let r = self.cur_mut().alloc_reg();
                    self.emit_load_var(r, &name);
                    r
                };
                self.emit_compound_op(op, dst, lhs, right)?;
                self.emit_store_var(&name, dst);
                self.cur_mut().next_reg = save;
                Ok(())
            }
            SimpleAssignmentTargetData::MemberExpression(mem) => {
                let save = self.cur().next_reg;
                let obj_reg = self.cur_mut().alloc_reg();
                let cur_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(mem.object(self.ast), obj_reg)?;
                if !mem.computed(self.ast)
                    && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
                {
                    let key_id = self.intern_str(&key_name);
                    let ic1 = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::GetProp {
                        dst: cur_reg,
                        obj: obj_reg,
                        key: key_id,
                        ic: ic1,
                    });
                    self.emit_compound_op(op, dst, cur_reg, right)?;
                    let ic2 = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::SetProp {
                        obj: obj_reg,
                        key: key_id,
                        val: dst,
                        ic: ic2,
                    });
                } else {
                    let key_reg = self.cur_mut().alloc_reg();
                    self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                    self.cur_mut().emit(Instr::GetElem {
                        dst: cur_reg,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    self.emit_compound_op(op, dst, cur_reg, right)?;
                    self.cur_mut().emit(Instr::SetElem {
                        obj: obj_reg,
                        key: key_reg,
                        val: dst,
                    });
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            _ => Err(CompileError {
                message: "Unsupported compound assignment target".to_owned(),
            }),
        }
    }

    fn emit_compound_op(
        &mut self,
        op: AssignmentOperator,
        dst: u16,
        lhs: u16,
        right: Expr<B>,
    ) -> Result<(), CompileError> {
        match op {
            AssignmentOperator::LogicalAndAssign => {
                if dst != lhs {
                    self.cur_mut().emit(Instr::Move { dst, src: lhs });
                }
                let skip = self.cur_mut().emit(Instr::JumpIfFalse {
                    cond: dst,
                    target: 0,
                });
                self.compile_expr_into(right, dst)?;
                let after = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, after);
                return Ok(());
            }
            AssignmentOperator::LogicalOrAssign => {
                if dst != lhs {
                    self.cur_mut().emit(Instr::Move { dst, src: lhs });
                }
                let skip = self.cur_mut().emit(Instr::JumpIfTrue {
                    cond: dst,
                    target: 0,
                });
                self.compile_expr_into(right, dst)?;
                let after = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, after);
                return Ok(());
            }
            AssignmentOperator::NullishAssign => {
                if dst != lhs {
                    self.cur_mut().emit(Instr::Move { dst, src: lhs });
                }
                let skip = self.cur_mut().emit(Instr::JumpIfNotNullish {
                    val: dst,
                    target: 0,
                });
                self.compile_expr_into(right, dst)?;
                let after = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, after);
                return Ok(());
            }
            _ => {}
        }

        let rhs = self.compile_operand(right)?;
        let instr = match op {
            AssignmentOperator::AddAssign => Instr::Add { dst, lhs, rhs },
            AssignmentOperator::SubtractAssign => Instr::Sub { dst, lhs, rhs },
            AssignmentOperator::MultiplyAssign => Instr::Mul { dst, lhs, rhs },
            AssignmentOperator::DivideAssign => Instr::Div { dst, lhs, rhs },
            AssignmentOperator::ModuloAssign => Instr::Rem { dst, lhs, rhs },
            AssignmentOperator::ExponentAssign => Instr::Pow { dst, lhs, rhs },
            AssignmentOperator::LeftShiftAssign => Instr::Shl { dst, lhs, rhs },
            AssignmentOperator::RightShiftAssign => Instr::Shr { dst, lhs, rhs },
            AssignmentOperator::UnsignedRightShiftAssign => Instr::Ushr { dst, lhs, rhs },
            AssignmentOperator::BitwiseAndAssign => Instr::BitAnd { dst, lhs, rhs },
            AssignmentOperator::BitwiseOrAssign => Instr::BitOr { dst, lhs, rhs },
            AssignmentOperator::BitwiseXorAssign => Instr::BitXor { dst, lhs, rhs },
            _ => unreachable!(),
        };
        self.cur_mut().emit(instr);
        Ok(())
    }

    fn store_assignment_target(
        &mut self,
        target: AssignmentTarget<B>,
        val_reg: u16,
    ) -> Result<(), CompileError> {
        match self.ast.assignment_target_data(target) {
            AssignmentTargetData::SimpleAssignmentTarget(s) => self.store_simple_target(s, val_reg),
            AssignmentTargetData::ArrayAssignmentTarget(ap) => {
                let bp = unsafe { BindingPattern::from_node_id_unchecked(ap.node_id()) };
                self.bind_pattern(bp, val_reg, false, false)
            }
            AssignmentTargetData::ObjectAssignmentTarget(op) => {
                let bp = unsafe { BindingPattern::from_node_id_unchecked(op.node_id()) };
                self.bind_pattern(bp, val_reg, false, false)
            }
        }
    }

    fn store_simple_target(
        &mut self,
        target: SimpleAssignmentTarget<B>,
        val_reg: u16,
    ) -> Result<(), CompileError> {
        match self.ast.simple_assignment_target_data(target) {
            SimpleAssignmentTargetData::IdentifierReference(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
                self.emit_store_var(&name, val_reg);
                Ok(())
            }
            SimpleAssignmentTargetData::MemberExpression(mem) => {
                let save = self.cur().next_reg;
                let obj_reg = self.compile_operand(mem.object(self.ast))?;
                if !mem.computed(self.ast)
                    && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
                {
                    let key_id = self.intern_str(&key_name);
                    let ic = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::SetProp {
                        obj: obj_reg,
                        key: key_id,
                        val: val_reg,
                        ic,
                    });
                } else {
                    let key_reg = self.cur_mut().alloc_reg();
                    self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                    self.cur_mut().emit(Instr::SetElem {
                        obj: obj_reg,
                        key: key_reg,
                        val: val_reg,
                    });
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            _ => Err(CompileError {
                message: "Unsupported assignment target".to_owned(),
            }),
        }
    }

    fn compile_member_get(
        &mut self,
        mem: MemberExpression<B>,
        dst: u16,
    ) -> Result<(), CompileError> {
        let save = self.cur().next_reg;
        let obj_reg = self.compile_operand(mem.object(self.ast))?;
        let opt_jump = if mem.optional(self.ast) {
            self.cur_mut().emit(Instr::LoadUndef { dst });
            Some(self.cur_mut().emit(Instr::JumpIfNullish {
                val: obj_reg,
                target: 0,
            }))
        } else {
            None
        };

        if !mem.computed(self.ast)
            && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
        {
            let key_id = self.intern_str(&key_name);
            let ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::GetProp {
                dst,
                obj: obj_reg,
                key: key_id,
                ic,
            });
        } else {
            let key_reg = self.cur_mut().alloc_reg();
            self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
            self.cur_mut().emit(Instr::GetElem {
                dst,
                obj: obj_reg,
                key: key_reg,
            });
        }

        if let Some(jp) = opt_jump {
            let after = self.cur().current_pc();
            self.cur_mut().patch_jump(jp, after);
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn compile_call(&mut self, call: CallExpression<B>, dst: u16) -> Result<(), CompileError> {
        let args: Vec<Argument<B>> = call
            .arguments(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();
        let has_spread = args
            .iter()
            .any(|&a| matches!(self.ast.argument_data(a), ArgumentData::SpreadElement(_)));
        let callee = call.callee(self.ast);

        // Spread call path
        if has_spread {
            let save = self.cur().next_reg;
            let this_reg = self.cur_mut().alloc_reg();
            let callee_reg = self.cur_mut().alloc_reg();
            if let ExprData::MemberExpression(mem) = self.ast.expr_data(callee) {
                self.compile_expr_into(mem.object(self.ast), this_reg)?;
                if !mem.computed(self.ast)
                    && let Some(kname) = self.static_property_key_name(mem.property(self.ast))
                {
                    let key_id = self.intern_str(&kname);
                    let ic = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::GetProp {
                        dst: callee_reg,
                        obj: this_reg,
                        key: key_id,
                        ic,
                    });
                } else {
                    let kreg = self.cur_mut().alloc_reg();
                    self.compile_property_key_expr(mem.property(self.ast), kreg)?;
                    self.cur_mut().emit(Instr::GetElem {
                        dst: callee_reg,
                        obj: this_reg,
                        key: kreg,
                    });
                }
            } else {
                self.cur_mut().emit(Instr::LoadUndef { dst: this_reg });
                self.compile_expr_into(callee, callee_reg)?;
            }

            let arr_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::NewArray {
                dst: arr_reg,
                start: 0,
                count: 0,
            });
            let tmp = self.cur_mut().alloc_reg();
            for arg in args {
                match self.ast.argument_data(arg) {
                    ArgumentData::Expr(e) => {
                        self.compile_expr_into(e, tmp)?;
                        self.cur_mut().emit(Instr::ArrayPush {
                            arr: arr_reg,
                            val: tmp,
                        });
                    }
                    ArgumentData::SpreadElement(sp) => {
                        self.compile_expr_into(sp.argument(self.ast), tmp)?;
                        self.cur_mut().emit(Instr::ArraySpread {
                            arr: arr_reg,
                            src: tmp,
                        });
                    }
                }
            }
            self.cur_mut().emit(Instr::CallSpread {
                dst,
                callee: callee_reg,
                this_reg,
                args_arr: arr_reg,
            });
            self.cur_mut().next_reg = save;
            return Ok(());
        }

        // Fast path 1: Direct call to known immutable top-level function (`CallKnown`).
        if !call.optional(self.ast)
            && let ExprData::IdentifierReference(ident) = self.ast.expr_data(callee)
        {
            let name = self.ast.get_utf8(ident.name(self.ast)).to_owned();
            if self.resolve_variable(&name).is_none() {
                let known_proto = self
                    .semantic
                    .reference_of(ident.node_id().into_raw())
                    .and_then(|rid| {
                        self.semantic
                            .reference_candidates(rid)
                            .find_map(|sid| self.known_functions.get(&sid).copied())
                    })
                    .or_else(|| self.known_functions_by_name.get(&name).map(|&(_, pid)| pid));
                if let Some(proto_id) = known_proto {
                    let save = self.cur().next_reg;
                    let argc = args.len() as u16;
                    let args_start = self.cur_mut().alloc_regs(argc);
                    for (i, arg) in args.into_iter().enumerate() {
                        if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                            self.compile_expr_into(e, args_start + i as u16)?;
                        }
                    }
                    self.cur_mut().emit(Instr::CallKnown {
                        dst,
                        proto_id,
                        args_start,
                        argc,
                    });
                    self.cur_mut().next_reg = save;
                    return Ok(());
                }
            }
        }

        // Fast path 2: Method call `obj.method(...)` -> `CallMethod` with IC.
        if let ExprData::MemberExpression(mem) = self.ast.expr_data(callee)
            && !mem.computed(self.ast)
            && !mem.optional(self.ast)
            && !call.optional(self.ast)
            && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
        {
            let save = self.cur().next_reg;
            let obj_reg = self.compile_operand(mem.object(self.ast))?;
            let argc = args.len() as u16;
            let args_start = self.cur_mut().alloc_regs(argc);
            for (i, arg) in args.into_iter().enumerate() {
                if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                    self.compile_expr_into(e, args_start + i as u16)?;
                }
            }
            let key_id = self.intern_str(&key_name);
            let ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::CallMethod {
                dst,
                obj: obj_reg,
                key: key_id,
                args_start,
                argc,
                ic,
            });
            self.cur_mut().next_reg = save;
            return Ok(());
        }

        // General call path
        let save = self.cur().next_reg;
        let callee_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(callee, callee_reg)?;
        let opt_jump = if call.optional(self.ast) {
            self.cur_mut().emit(Instr::LoadUndef { dst });
            Some(self.cur_mut().emit(Instr::JumpIfNullish {
                val: callee_reg,
                target: 0,
            }))
        } else {
            None
        };

        let argc = args.len() as u16;
        let args_start = self.cur_mut().alloc_regs(argc);
        for (i, arg) in args.into_iter().enumerate() {
            if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                self.compile_expr_into(e, args_start + i as u16)?;
            }
        }
        self.cur_mut().emit(Instr::Call {
            dst,
            callee: callee_reg,
            args_start,
            argc,
        });
        if let Some(jp) = opt_jump {
            let after = self.cur().current_pc();
            self.cur_mut().patch_jump(jp, after);
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn compile_new(&mut self, new_expr: NewExpression<B>, dst: u16) -> Result<(), CompileError> {
        let save = self.cur().next_reg;
        let callee_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(new_expr.callee(self.ast), callee_reg)?;

        let args: Vec<Argument<B>> = new_expr
            .arguments(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();
        let argc = args.len() as u16;
        let args_start = self.cur_mut().alloc_regs(argc);
        for (i, arg) in args.into_iter().enumerate() {
            if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                self.compile_expr_into(e, args_start + i as u16)?;
            }
        }
        self.cur_mut().emit(Instr::Construct {
            dst,
            callee: callee_reg,
            args_start,
            argc,
        });
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn compile_array_literal(
        &mut self,
        arr: ArrayExpression<B>,
        dst: u16,
    ) -> Result<(), CompileError> {
        let elements: Vec<Option<Argument<B>>> = arr
            .elements(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();
        let has_spread = elements.iter().any(|e| {
            e.is_some_and(|a| matches!(self.ast.argument_data(a), ArgumentData::SpreadElement(_)))
        });

        let save = self.cur().next_reg;
        if !has_spread && elements.len() <= 32 {
            let count = elements.len() as u16;
            let start = self.cur_mut().alloc_regs(count);
            for (i, el) in elements.into_iter().enumerate() {
                match el {
                    Some(arg) => {
                        if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                            self.compile_expr_into(e, start + i as u16)?;
                        }
                    }
                    None => {
                        self.cur_mut().emit(Instr::LoadUndef {
                            dst: start + i as u16,
                        });
                    }
                }
            }
            self.cur_mut().emit(Instr::NewArray { dst, start, count });
        } else {
            self.cur_mut().emit(Instr::NewArray {
                dst,
                start: 0,
                count: 0,
            });
            let tmp = self.cur_mut().alloc_reg();
            for el in elements {
                match el {
                    Some(arg) => match self.ast.argument_data(arg) {
                        ArgumentData::Expr(e) => {
                            self.compile_expr_into(e, tmp)?;
                            self.cur_mut().emit(Instr::ArrayPush { arr: dst, val: tmp });
                        }
                        ArgumentData::SpreadElement(sp) => {
                            self.compile_expr_into(sp.argument(self.ast), tmp)?;
                            self.cur_mut()
                                .emit(Instr::ArraySpread { arr: dst, src: tmp });
                        }
                    },
                    None => {
                        self.cur_mut().emit(Instr::LoadUndef { dst: tmp });
                        self.cur_mut().emit(Instr::ArrayPush { arr: dst, val: tmp });
                    }
                }
            }
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn compile_object_literal(
        &mut self,
        obj: ObjectExpression<B>,
        dst: u16,
    ) -> Result<(), CompileError> {
        let props: Vec<ObjectPropertyKind<B>> = obj
            .properties(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .collect();

        self.cur_mut().emit(Instr::NewObject {
            dst,
            cap: props.len().min(u16::MAX as usize) as u16,
        });

        let save = self.cur().next_reg;
        let val_reg = self.cur_mut().alloc_reg();
        for prop in props {
            match self.ast.object_property_kind_data(prop) {
                ObjectPropertyKindData::SpreadElement(sp) => {
                    self.compile_expr_into(sp.argument(self.ast), val_reg)?;
                    self.cur_mut().emit(Instr::ObjectSpread {
                        obj: dst,
                        src: val_reg,
                    });
                }
                ObjectPropertyKindData::ObjectProperty(p) => {
                    self.compile_expr_into(p.value(self.ast), val_reg)?;
                    let kind = p.kind(self.ast);
                    if kind == PropertyKind::Get || kind == PropertyKind::Set {
                        let key_reg = self.cur_mut().alloc_reg();
                        if p.computed(self.ast) {
                            self.compile_property_key_expr(p.key(self.ast), key_reg)?;
                        } else if let Some(kname) = self.static_property_key_name(p.key(self.ast)) {
                            let sid = self.intern_str(&kname);
                            let cid = self.add_const(ConstValue::Str(sid));
                            self.cur_mut().emit(Instr::LoadConst {
                                dst: key_reg,
                                idx: cid,
                            });
                        } else {
                            self.compile_property_key_expr(p.key(self.ast), key_reg)?;
                        }
                        self.cur_mut().emit(Instr::DefineAccessor {
                            obj: dst,
                            key: key_reg,
                            func: val_reg,
                            is_setter: kind == PropertyKind::Set,
                        });
                        self.cur_mut().next_reg = val_reg + 1;
                    } else if p.computed(self.ast) {
                        let key_reg = self.cur_mut().alloc_reg();
                        self.compile_property_key_expr(p.key(self.ast), key_reg)?;
                        self.cur_mut().emit(Instr::SetElem {
                            obj: dst,
                            key: key_reg,
                            val: val_reg,
                        });
                        self.cur_mut().next_reg = val_reg + 1;
                    } else if let Some(kname) = self.static_property_key_name(p.key(self.ast)) {
                        let key_id = self.intern_str(&kname);
                        let ic = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(Instr::SetProp {
                            obj: dst,
                            key: key_id,
                            val: val_reg,
                            ic,
                        });
                    } else {
                        let key_reg = self.cur_mut().alloc_reg();
                        self.compile_property_key_expr(p.key(self.ast), key_reg)?;
                        self.cur_mut().emit(Instr::SetElem {
                            obj: dst,
                            key: key_reg,
                            val: val_reg,
                        });
                        self.cur_mut().next_reg = val_reg + 1;
                    }
                }
            }
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn static_property_key_name(&self, key: PropertyKey<B>) -> Option<String> {
        match self.ast.property_key_data(key) {
            PropertyKeyData::IdentifierName(id) => {
                Some(self.ast.get_utf8(id.name(self.ast)).to_owned())
            }
            PropertyKeyData::Expr(e) => match self.ast.expr_data(e) {
                ExprData::StringLiteral(s) => Some(
                    self.ast
                        .get_wtf8(s.value(self.ast))
                        .to_string_lossy()
                        .into_owned(),
                ),
                ExprData::NumericLiteral(n) => Some(sje_value::format_js_number(n.value(self.ast))),
                _ => None,
            },
        }
    }

    fn compile_property_key_expr(
        &mut self,
        key: PropertyKey<B>,
        dst: u16,
    ) -> Result<(), CompileError> {
        match self.ast.property_key_data(key) {
            PropertyKeyData::IdentifierName(id) => {
                let s = self.ast.get_utf8(id.name(self.ast)).to_owned();
                let sid = self.intern_str(&s);
                let cid = self.add_const(ConstValue::Str(sid));
                self.cur_mut().emit(Instr::LoadConst { dst, idx: cid });
                Ok(())
            }
            PropertyKeyData::Expr(e) => self.compile_expr_into(e, dst),
        }
    }
}

/// Uses SWC Next's [`Semantic`] scope & reference graph to detect every symbol
/// referenced across a function boundary so non-captured locals stay in flat registers.
fn compute_captured_symbols(semantic: &Semantic<'_>) -> FxHashSet<SymbolId> {
    let mut captured = FxHashSet::default();
    for entry in semantic.iter_symbols() {
        let sym_id = entry.id;
        let decl_scope = semantic.scope_of_symbol(sym_id);
        let decl_fn = enclosing_function_scope(semantic, decl_scope);
        for &ref_id in semantic.uses(sym_id) {
            let ref_scope = semantic.reference(ref_id).scope;
            let ref_fn = enclosing_function_scope(semantic, ref_scope);
            if ref_fn != decl_fn {
                captured.insert(sym_id);
                break;
            }
        }
    }
    captured
}

fn enclosing_function_scope(semantic: &Semantic<'_>, scope_id: ScopeId) -> ScopeId {
    semantic.scope(scope_id).hoist_target
}
