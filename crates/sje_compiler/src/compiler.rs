//! SWC Next AST & semantic analysis lowering to SJE register bytecode IR.

use std::borrow::Cow;
use std::cell::{Cell, RefCell, RefMut};

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use swc_next_allocator::{Allocator, Idx};
use swc_next_ecma_ast::*;
use swc_next_ecma_parser::{CommentMode, NoTokenParserConfig, Options, Parser};
use swc_next_ecma_semantic::{
    AnalyzeOptions, Semantic, SymbolFlags, SyntaxChecks, scope::ScopeKind,
};

use crate::{
    ir::{
        CompiledModule, ConstValue, DECORATOR_FLAG_STATIC, DECORATOR_KIND_ACCESSOR,
        DECORATOR_KIND_CLASS, DECORATOR_KIND_FIELD, DECORATOR_KIND_GETTER, DECORATOR_KIND_METHOD,
        DECORATOR_KIND_SETTER, DirectEvalContext, EvalBinding, EvalBindingKind, ExceptionHandler,
        FN_NAME_PREFIX_GET, FN_NAME_PREFIX_NONE, FN_NAME_PREFIX_SET, FunctionProto,
        GlobalDeclarations, Instr, METHOD_KIND_GET, METHOD_KIND_METHOD, METHOD_KIND_SET,
        MODULE_NAME_ALL, MODULE_NAME_DEFERRED, ModuleDep, ModuleImportEntry, ModuleIndirectExport,
        ModuleLocalExport, ModuleRecord, ReturnHandler, SourceRange, UpvalueDesc,
    },
    optimizer::optimize_module,
};

/// Position of a compile diagnostic in a named source. Lines and columns start at 1, and a
/// column counts UTF-16 code units like a JavaScript string index.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceLocation {
    pub filename: String,
    pub line: u32,
    pub column: u32,
}

/// Compilation error with source diagnostic messages.
#[derive(Clone, Debug)]
pub struct CompileError {
    pub message: String,
    /// Position of the first diagnostic, when the diagnostic has a source span.
    pub location: Option<SourceLocation>,
}

impl CompileError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            location: None,
        }
    }
}

/// Writes the message and, when known, the position as `message (file:line:column)`.
impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)?;
        if let Some(location) = &self.location {
            write!(
                f,
                " ({}:{}:{})",
                location.filename, location.line, location.column
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for CompileError {}

/// A class element that the class definition defines or decorates after it creates the
/// class constructor and its prototype.
#[derive(Clone, Copy)]
enum ClassMember<B> {
    /// A method, getter, or setter, and whether it is static.
    Method(MethodDefinition<B>, bool),
    /// A field with decorators.
    DecoratedField(PropertyDefinition<B>),
    /// An `accessor` field, which defines a getter and a setter.
    Accessor(PropertyDefinition<B>),
}

/// What the context object of a decorator describes.
#[derive(Clone, Copy)]
struct DecoratorTarget {
    /// A `DECORATOR_KIND_*` constant, optionally combined with `DECORATOR_FLAG_STATIC`.
    kind: u16,
    /// The register of the `name` property.
    name_reg: u16,
    /// The register of the array that `addInitializer` appends to.
    inits_reg: u16,
    /// The functions of the `access` property when the element is private.
    private_access: Option<PrivateAccess>,
}

/// The function prototypes of the `access` object for a private class element. They use the
/// private name, which the runtime cannot look up by a property key.
#[derive(Clone, Copy)]
struct PrivateAccess {
    has: u32,
    get: Option<u32>,
    set: Option<u32>,
}

/// A function that the field initializer installs as a private method or as one half of a
/// private accessor of the new instance.
struct InstancePrivateFn<'a> {
    elem_idx: usize,
    name: &'a str,
    /// The synthetic binding that holds the function.
    var: String,
    /// The `Instr::DefinePrivate` kind.
    kind: u8,
}

/// The `Instr::DefinePrivate` kind of a private method.
const PRIVATE_KIND_METHOD: u8 = 1;
/// The `Instr::DefinePrivate` kind of a private getter.
const PRIVATE_KIND_GET: u8 = 2;
/// The `Instr::DefinePrivate` kind of a private setter.
const PRIVATE_KIND_SET: u8 = 3;

/// Internal compilation failure inside `ModuleCompiler`.
///
/// Boxing `CompileError` keeps `Result<T, CompileFailure>` to 16 bytes so hot
/// compilation paths return in registers, while `Bail` and `NeedCaptureScan`
/// drive single-pass fast-path fallback and lazy per-function capture scanning.
enum CompileFailure {
    /// Bail out of the single-pass fast path and retry with full semantic analysis.
    Bail,
    /// A nested function was encountered inside `fn_stack[1]` before capture
    /// analysis ran on that function; unwind to `fn_stack[1]`, scan captures,
    /// and recompile that function once.
    NeedCaptureScan,
    /// Hard compilation error.
    Error(Box<CompileError>),
}

impl CompileFailure {
    #[cold]
    #[inline(never)]
    fn error(message: impl Into<String>) -> Self {
        Self::Error(Box::new(CompileError::new(message)))
    }

    #[cold]
    #[inline(never)]
    fn into_error(self) -> CompileError {
        match self {
            Self::Error(e) => *e,
            Self::Bail | Self::NeedCaptureScan => {
                unreachable!("fast-path bail signal cannot escape full semantic compilation")
            }
        }
    }
}

type CompileResult<T = ()> = Result<T, CompileFailure>;

/// Parses, semantically checks, compiles, and optimizes JavaScript script source code
/// into a [`CompiledModule`].
pub fn compile_source(source: &str, filename: &str) -> Result<CompiledModule, CompileError> {
    compile_with_source_type(source, filename, SourceType::Script, None, &[])
}

/// Compiles the source code of a direct eval call (ECMA-262 PerformEval with
/// `direct = true`) whose call site has the static context `ctx`.
///
/// Besides the checks of [`compile_source`], this inherits strict mode from the call site
/// and applies the early errors that depend on the call site: `arguments` in a class field
/// initializer, and `var` declarations that conflict with lexical declarations around the
/// call (EvalDeclarationInstantiation step 3).
pub fn compile_direct_eval_source(
    source: &str,
    filename: &str,
    ctx: &DirectEvalContext,
) -> Result<CompiledModule, CompileError> {
    compile_eval(source, filename, ctx, Vec::new())
}

/// Compiles eval source while retaining the raw code units in RegExp literals.
/// The parser takes UTF-8, so record the byte positions of replacement
/// characters that actually represent lone surrogates.
pub fn compile_eval_utf16(
    units: &[u16],
    filename: &str,
    ctx: &DirectEvalContext,
) -> Result<CompiledModule, CompileError> {
    let mut source = String::new();
    let mut unpaired = Vec::new();
    for decoded in char::decode_utf16(units.iter().copied()) {
        source.push(decoded.unwrap_or_else(|e| {
            unpaired.push((source.len(), e.unpaired_surrogate()));
            char::REPLACEMENT_CHARACTER
        }));
    }
    compile_eval(&source, filename, ctx, unpaired)
}

fn compile_eval(
    source: &str,
    filename: &str,
    ctx: &DirectEvalContext,
    mut unpaired: Vec<(usize, u16)>,
) -> Result<CompiledModule, CompileError> {
    if ctx.strict {
        // The parser has no option for strict scripts, so add a directive. It goes on an
        // existing line to keep line numbers, after a hashbang comment that must stay first.
        // The compiler skips this directive when it finds the completion value of the script.
        const DIRECTIVE: &str = "'use strict';";
        let (strict_source, insert) = if source.starts_with("#!") {
            match source.find(['\n', '\r', '\u{2028}', '\u{2029}']) {
                Some(lt) => {
                    let after_lt = lt + source[lt..].chars().next().map_or(0, char::len_utf8);
                    let (head, tail) = source.split_at(after_lt);
                    (format!("{head}{DIRECTIVE}{tail}"), after_lt)
                }
                None => (format!("{source}\n{DIRECTIVE}"), source.len()),
            }
        } else {
            (format!("{DIRECTIVE}{source}"), 0)
        };
        for (pos, _) in &mut unpaired {
            if *pos >= insert {
                *pos += DIRECTIVE.len();
            }
        }
        compile_with_source_type(
            &strict_source,
            filename,
            SourceType::Script,
            Some(ctx),
            &unpaired,
        )
        // The directive moved the source offsets, so the position does not match the caller's
        // source.
        .map_err(|e| CompileError {
            location: None,
            ..e
        })
    } else {
        compile_with_source_type(source, filename, SourceType::Script, Some(ctx), &unpaired)
    }
}

/// Parses, semantically checks, compiles, and optimizes an ECMAScript module
/// (supporting `import`/`export`, live bindings, `import.meta`, dynamic `import()`,
/// JSON import attributes, and top-level `await`) into a [`CompiledModule`].
/// For `.ts` and `.mts` modules, SWC Next lowers TypeScript before bytecode
/// generation. This does not check types.
pub fn compile_module_source(source: &str, filename: &str) -> Result<CompiledModule, CompileError> {
    compile_with_source_type(source, filename, SourceType::Module, None, &[])
}

/// Maximum retained arena capacity for the thread-local parser allocator.
/// Arenas larger than this are dropped after compilation so a huge file does
/// not permanently pin memory on the thread.
const MAX_RETAINED_ALLOCATOR_BYTES: usize = 2 * 1024 * 1024;

/// Maximum bindings in a single scope or top-level functions handled on the
/// linear fast-analysis path before falling back to full semantic analysis.
const FAST_ANALYZE_LINEAR_LIMIT: usize = 64;

/// Maximum constant pool size searched linearly before spilling into a hash map.
const CONST_POOL_LINEAR_THRESHOLD: usize = 16;

/// Maximum string pool size searched linearly before spilling into a hash map.
const STRING_POOL_LINEAR_THRESHOLD: usize = 24;

/// Maximum entries kept inline before spilling `KnownFunctions` / `ConstGlobals` to hash tables.
const SMALL_LINEAR_THRESHOLD: usize = 16;

/// Lookup table mapping `NodeKind as u8` to fast-path classification:
/// - `0`: disallowed construct (fall back to full semantic analysis)
/// - `1`: allowed non-function node
/// - `2`: allowed function node (`Function` or `ArrowFunctionExpression`)
const FAST_NODE_KIND_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    const ALLOWED: &[NodeKind] = &[
        NodeKind::Program,
        NodeKind::ThisExpression,
        NodeKind::StringLiteral,
        NodeKind::NumericLiteral,
        NodeKind::BigIntLiteral,
        NodeKind::BooleanLiteral,
        NodeKind::NullLiteral,
        NodeKind::TemplateLiteral,
        NodeKind::TemplateElement,
        NodeKind::IdentifierReference,
        NodeKind::BindingIdentifier,
        NodeKind::IdentifierName,
        NodeKind::BinaryExpression,
        NodeKind::LogicalExpression,
        NodeKind::ConditionalExpression,
        NodeKind::UnaryExpression,
        NodeKind::UpdateExpression,
        NodeKind::AssignmentExpression,
        NodeKind::VariableDeclaration,
        NodeKind::VariableDeclarator,
        NodeKind::IfStatement,
        NodeKind::ForStatement,
        NodeKind::BreakStatement,
        NodeKind::ContinueStatement,
        NodeKind::ExpressionStatement,
        NodeKind::ReturnStatement,
        NodeKind::ThrowStatement,
        NodeKind::DebuggerStatement,
        NodeKind::EmptyStatement,
        NodeKind::FunctionBody,
        NodeKind::BlockStatement,
        NodeKind::WhileStatement,
        NodeKind::DoWhileStatement,
        NodeKind::FormalParameters,
        NodeKind::FormalParameter,
        NodeKind::ArrayExpression,
        NodeKind::ObjectExpression,
        NodeKind::SpreadElement,
        NodeKind::ObjectProperty,
        NodeKind::ParenthesizedExpression,
        NodeKind::SequenceExpression,
        NodeKind::MemberExpression,
        NodeKind::CallExpression,
        NodeKind::ChainExpression,
        NodeKind::TaggedTemplateExpression,
        NodeKind::NewExpression,
    ];
    let mut i = 0;
    while i < ALLOWED.len() {
        lut[ALLOWED[i] as usize] = 1;
        i += 1;
    }
    lut[NodeKind::Function as usize] = 2;
    lut[NodeKind::ArrowFunctionExpression as usize] = 2;
    lut
};

/// Flat O(node_count) prefilter over `ast.node_kinds()`.
///
/// Returns `Some(total_fn_count)` when every node kind in the AST is in the
/// fast-path whitelist, where `total_fn_count` is the count of `Function` and
/// `ArrowFunctionExpression` nodes. Returns `None` on the first disallowed kind.
#[inline]
fn fast_prefilter_script<B>(ast: &Ast<'_, B>) -> Option<usize> {
    let mut fn_count = 0usize;
    for &kind in &ast.node_kinds().raw {
        let tag = FAST_NODE_KIND_LUT[kind as usize];
        if tag == 0 {
            return None;
        }
        fn_count += (tag >> 1) as usize;
    }
    Some(fn_count)
}

/// How the code of a function references its implicit `arguments` object.
#[derive(Clone, Copy, Default)]
struct ArgumentsUse {
    /// An arrow function in the function references it.
    in_arrow: bool,
    /// The code of the function, or an arrow function in it, assigns to the binding.
    assigned: bool,
    /// The body declares a `var arguments`, which redeclares the binding without a new
    /// value.
    body_var: bool,
}

#[derive(Clone, Copy)]
enum FastFnBody<B> {
    Block(FunctionBody<B>),
    Expr(Expr<B>),
}

#[derive(Clone, Copy)]
struct FastCaptureBinding<'a> {
    name: &'a str,
    decl_node: NodeId,
    fn_depth: u16,
}

/// Maximum top-level bindings kept inline in [`FastState`] before spilling.
const FAST_TOP_BINDINGS_INLINE: usize = 8;

/// Inline state for single-pass fast compilation without `swc_next_ecma_semantic`.
struct FastState<'a> {
    /// Whether the script contains any function/arrow nodes beyond top-level
    /// function declarations. When `false`, zero closures exist anywhere.
    has_non_top_fns: bool,
    /// True while recompiling `fn_stack[1]` after targeted capture scanning.
    in_capture_scanned_fn: bool,
    /// Number of valid entries in `top_bindings_inline`.
    top_bindings_len: u8,
    /// Captured `NodeId`s for the currently compiling `fn_stack[1]` function
    /// (and functions nested inside it).
    captured: SmallVec<[NodeId; 8]>,
    /// Top-level binding names (top-level function declarations + top-level
    /// `let`/`const`) for duplicate detection.
    top_bindings_inline: [&'a str; FAST_TOP_BINDINGS_INLINE],
    top_bindings_overflow: Vec<&'a str>,
}

impl<'a> FastState<'a> {
    #[inline]
    fn new() -> Self {
        Self {
            has_non_top_fns: false,
            in_capture_scanned_fn: false,
            top_bindings_len: 0,
            captured: SmallVec::new(),
            top_bindings_inline: [""; FAST_TOP_BINDINGS_INLINE],
            top_bindings_overflow: Vec::new(),
        }
    }

    #[inline]
    fn insert_top_binding(&mut self, name: &'a str) -> CompileResult {
        let inline_len = usize::from(self.top_bindings_len);
        let total = inline_len + self.top_bindings_overflow.len();
        if total >= FAST_ANALYZE_LINEAR_LIMIT {
            return Err(CompileFailure::Bail);
        }
        if self.top_bindings_inline[..inline_len].contains(&name)
            || self.top_bindings_overflow.contains(&name)
        {
            return Err(CompileFailure::Bail);
        }
        if inline_len < FAST_TOP_BINDINGS_INLINE {
            self.top_bindings_inline[inline_len] = name;
            self.top_bindings_len += 1;
        } else {
            self.top_bindings_overflow.push(name);
        }
        Ok(())
    }
}

thread_local! {
    static PARSER_ALLOC: RefCell<Allocator> = RefCell::new(Allocator::default());
}

struct ParserAllocGuard<'a> {
    alloc: RefMut<'a, Allocator>,
}

impl Drop for ParserAllocGuard<'_> {
    fn drop(&mut self) {
        self.alloc.reset();
        if self.alloc.allocated_bytes() > MAX_RETAINED_ALLOCATOR_BYTES {
            *self.alloc = Allocator::default();
        }
    }
}

fn with_parser_allocator<R>(f: impl FnOnce(&Allocator) -> R) -> R {
    let mut f = Some(f);
    if let Ok(Some(res)) = PARSER_ALLOC.try_with(|cell| {
        cell.try_borrow_mut().ok().map(|alloc| {
            let guard = ParserAllocGuard { alloc };
            (f.take().unwrap())(&guard.alloc)
        })
    }) {
        return res;
    }
    // Re-entrant compilation or thread teardown: fall back to a fresh allocator.
    let alloc = Allocator::default();
    (f.take().unwrap())(&alloc)
}

fn check_diagnostics(
    diagnostics: &[Diagnostic],
    source: &str,
    filename: &str,
) -> Result<(), CompileError> {
    let Some(first) = diagnostics.first() else {
        return Ok(());
    };
    let messages: Vec<_> = diagnostics.iter().map(|d| d.message.to_string()).collect();
    Err(CompileError {
        message: format!("SyntaxError: {}", messages.join("; ")),
        location: source_location(source, filename, first.span.start),
    })
}

/// Maps a byte offset of `source` to a 1-based line and UTF-16 column. Line breaks are the
/// ECMAScript line terminators, and `\r\n` counts once.
fn source_location(source: &str, filename: &str, offset: u32) -> Option<SourceLocation> {
    let head = source.get(..usize::try_from(offset).ok()?)?;
    let (mut line, mut column) = (1, 1);
    let mut chars = head.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\r' if chars.peek() == Some(&'\n') => {}
            '\n' | '\r' | '\u{2028}' | '\u{2029}' => {
                line += 1;
                column = 1;
            }
            _ => column += c.len_utf16() as u32,
        }
    }
    Some(SourceLocation {
        filename: filename.to_owned(),
        line,
        column,
    })
}

fn compile_with_source_type(
    source: &str,
    filename: &str,
    source_type: SourceType,
    eval_ctx: Option<&DirectEvalContext>,
    unpaired: &[(usize, u16)],
) -> Result<CompiledModule, CompileError> {
    let mut module = with_parser_allocator(|allocator| {
        let is_module = source_type == SourceType::Module;
        let typescript = is_module && (filename.ends_with(".ts") || filename.ends_with(".mts"));
        let options = Options {
            source_type,
            lang: if typescript { Lang::Ts } else { Lang::Js },
            preserve_parens: false,
            comments: CommentMode::None,
            decode_jsx_html_entities: false,
        };

        let mut parsed = Parser::init(allocator, source, options, NoTokenParserConfig).parse();
        check_diagnostics(&parsed.diagnostics, source, filename)?;
        if typescript {
            use swc_next_ecma_transformer::{
                Transformer, TransformerOptions, normalize::Normalizer,
            };

            Normalizer::normalize_runtime(&mut parsed.ast);
            let analyzed = swc_next_ecma_semantic::analyze(
                &mut parsed.ast,
                AnalyzeOptions {
                    check_syntax: SyntaxChecks::all(),
                },
            );
            check_diagnostics(&analyzed.diagnostics, source, filename)?;
            let transformed = Transformer::transform(
                analyzed.semantic,
                TransformerOptions {
                    filename: Some(filename.to_owned()),
                    typescript: Some(Default::default()),
                    ..Default::default()
                },
            );
            check_diagnostics(&transformed.diagnostics, source, filename)?;
        }

        // Fast path for clean non-strict JS scripts: flat O(node_count) NodeKind
        // prefilter followed by single-pass compilation with inline early-error,
        // binding, and CallKnown checks, plus lazy per-function capture scanning
        // only when a nested closure is encountered. Direct eval code with
        // call-site early errors needs the full semantic model.
        let needs_eval_checks = eval_ctx.is_some_and(|ctx| {
            ctx.in_class_field_initializer
                || (!ctx.strict && !ctx.lexical_names.is_empty())
                || !ctx.bindings.is_empty()
        });
        if !is_module && !needs_eval_checks {
            let fast_result: Option<CompiledModule> = parsed.ast.with(|ast| {
                let total_fn_count = fast_prefilter_script(ast)?;
                let mut ctx = ModuleCompiler::new_fast(ast, total_fn_count);
                if !typescript {
                    ctx.set_source(source);
                }
                ctx.set_eval_context(eval_ctx, unpaired);
                ctx.compile_program(ast.root_program())
                    .ok()
                    .filter(|()| !ctx.fast_arrow_arguments)
                    .map(|()| ctx.finish())
            });
            if let Some(module) = fast_result {
                return Ok(module);
            }
        }

        let sem_ret = swc_next_ecma_semantic::analyze(
            &parsed.ast,
            AnalyzeOptions {
                check_syntax: SyntaxChecks::all(),
            },
        );
        check_diagnostics(&sem_ret.diagnostics, source, filename)?;

        let semantic = sem_ret.semantic.semantic();
        // SAFETY: Only handles that `semantic` recorded for this same AST are read through
        // `raw_ast`, and the AST is not mutated while it is borrowed.
        let raw_ast = unsafe { parsed.ast.ast() };
        if let Some(eval_ctx) = eval_ctx {
            check_direct_eval_early_errors(raw_ast, semantic, eval_ctx)?;
        }
        parsed.ast.with(|ast| {
            let mut ctx =
                ModuleCompiler::new(ast, raw_ast, semantic, is_module, eval_ctx.is_some());
            if !typescript {
                ctx.set_source(source);
            }
            ctx.set_eval_context(eval_ctx, unpaired);
            ctx.compile_program(ast.root_program())
                .map_err(CompileFailure::into_error)?;
            Ok(ctx.finish())
        })
    })?;

    optimize_module(&mut module);
    Ok(module)
}

/// Applies the early errors of direct eval code that depend on the call site context `ctx`
/// (ECMA-262 PerformEval step 11 and EvalDeclarationInstantiation step 3).
fn check_direct_eval_early_errors(
    ast: &Ast<'_>,
    semantic: &Semantic<'_>,
    ctx: &DirectEvalContext,
) -> Result<(), CompileError> {
    // Strict eval code has its own variable environment, so its `var` declarations cannot
    // conflict with bindings around the call.
    if !ctx.strict && !semantic.scope(ScopeId::ROOT).flags.strict {
        for name in &ctx.lexical_names {
            let Some(sym) = semantic.binding(ScopeId::ROOT, name.as_bytes()) else {
                continue;
            };
            let declares_var = semantic.declarations(sym).any(|decl| {
                if decl.flags.contains(SymbolFlags::FUNCTION_SCOPED_VAR) {
                    // Annex B.3.2.3 skips the var binding of a block-level function on a
                    // conflict instead of throwing. Its node belongs to the lexical function.
                    semantic.symbol_of(decl.node) == Some(sym)
                } else {
                    decl.flags.contains(SymbolFlags::FUNCTION) && decl.scope == ScopeId::ROOT
                }
            });
            if declares_var {
                return Err(CompileError::new(format!(
                    "SyntaxError: Identifier '{name}' has already been declared"
                )));
            }
        }
    }
    // Additional early error rules for eval inside initializer: ContainsArguments.
    if ctx.in_class_field_initializer {
        for entry in semantic.iter_references() {
            let reference = entry.reference;
            if ast.get_utf8(reference.name) != "arguments" {
                continue;
            }
            let mut scope = Some(reference.scope);
            let mut in_function = false;
            while let Some(id) = scope {
                let s = semantic.scope(id);
                if s.flags.arguments_barrier {
                    in_function = true;
                    break;
                }
                scope = s.parent;
            }
            if !in_function {
                return Err(CompileError::new(
                    "SyntaxError: 'arguments' is not allowed in class field initializer",
                ));
            }
        }
    }
    Ok(())
}

/// Targeted capture-only scanner for a single top-level function (`fn_stack[1]`)
/// invoked lazily on the single-pass fast path only when a nested function or
/// arrow expression is encountered inside it.
///
/// Populates `captured` with the `BindingIdentifier` `NodeId`s of locals and
/// parameters referenced across a function boundary, and bails (`CompileFailure::Bail`)
/// on any TDZ-after-closure declaration or disallowed nested construct.
struct FastCaptureScanner<'a, 'c, B> {
    ast: &'a Ast<'a, B>,
    bindings: SmallVec<[FastCaptureBinding<'a>; 16]>,
    captured: &'c mut SmallVec<[NodeId; 8]>,
    fn_depth: u16,
    fn_count: usize,
}

impl<'a, 'c, B: Copy> FastCaptureScanner<'a, 'c, B> {
    fn scan(
        ast: &'a Ast<'a, B>,
        params: FormalParameters<B>,
        body: FastFnBody<B>,
        captured: &'c mut SmallVec<[NodeId; 8]>,
    ) -> CompileResult {
        captured.clear();
        let mut scanner = Self {
            ast,
            bindings: SmallVec::new(),
            captured,
            fn_depth: 1,
            fn_count: 1,
        };
        scanner.visit_params(params, 0)?;
        match body {
            FastFnBody::Block(fb) => {
                for id in fb.body(ast).iter() {
                    let stmt = ast.get_node_in_sub_range(id);
                    scanner.visit_stmt(stmt, 0, 1)?;
                }
                Ok(())
            }
            FastFnBody::Expr(expr) => scanner.visit_expr(expr),
        }
    }

    #[inline]
    fn record_ref(&mut self, name: &'a str) -> CompileResult {
        for b in self.bindings.iter().rev() {
            if b.name == name {
                if b.fn_depth < self.fn_depth && !self.captured.contains(&b.decl_node) {
                    if self.captured.len() >= FAST_ANALYZE_LINEAR_LIMIT {
                        return Err(CompileFailure::Bail);
                    }
                    self.captured.push(b.decl_node);
                }
                return Ok(());
            }
        }
        Ok(())
    }

    fn push_binding(
        &mut self,
        ident: BindingIdentifier<B>,
        scope_binding_start: usize,
        forbid_let_name: bool,
    ) -> CompileResult {
        let name = self.ast.get_utf8(ident.name(self.ast));
        if forbid_let_name && name == "let" {
            return Err(CompileFailure::Bail);
        }
        let scope_bindings = &self.bindings[scope_binding_start..];
        if scope_bindings.len() >= FAST_ANALYZE_LINEAR_LIMIT {
            return Err(CompileFailure::Bail);
        }
        for b in scope_bindings {
            if b.name == name {
                return Err(CompileFailure::Bail);
            }
        }
        self.bindings.push(FastCaptureBinding {
            name,
            decl_node: ident.node_id().into_raw(),
            fn_depth: self.fn_depth,
        });
        Ok(())
    }

    fn visit_params(
        &mut self,
        params: FormalParameters<B>,
        scope_binding_start: usize,
    ) -> CompileResult {
        if params.rest(self.ast).is_some() {
            return Err(CompileFailure::Bail);
        }
        for id in params.items(self.ast).iter() {
            let item = self.ast.get_node_in_sub_range(id);
            let FormalParameterItemData::FormalParameter(fp) =
                self.ast.formal_parameter_item_data(item)
            else {
                return Err(CompileFailure::Bail);
            };
            if fp.initializer(self.ast).is_some() || !fp.decorators(self.ast).is_empty() {
                return Err(CompileFailure::Bail);
            }
            let FormalParameterPatternData::BindingIdentifier(ident) =
                self.ast.formal_parameter_pattern_data(fp.pattern(self.ast))
            else {
                return Err(CompileFailure::Bail);
            };
            self.push_binding(ident, scope_binding_start, false)?;
        }
        Ok(())
    }

    fn visit_var_decl(
        &mut self,
        var_decl: VariableDeclaration<B>,
        scope_binding_start: usize,
        scope_entry_fn_count: usize,
    ) -> CompileResult {
        if !matches!(
            var_decl.kind(self.ast),
            VariableKind::Let | VariableKind::Const
        ) {
            return Err(CompileFailure::Bail);
        }
        for id in var_decl.declarators(self.ast).iter() {
            // Any lexical binding declared after a nested function in a local scope
            // (including in an earlier declarator's initializer) could be forward-
            // referenced by that closure (TDZ capture); defer to full semantic.
            if self.fn_count != scope_entry_fn_count {
                return Err(CompileFailure::Bail);
            }
            let decl = self.ast.get_node_in_sub_range(id);
            let BindingPatternData::BindingIdentifier(ident) =
                self.ast.binding_pattern_data(decl.id(self.ast))
            else {
                return Err(CompileFailure::Bail);
            };
            self.push_binding(ident, scope_binding_start, true)?;
            if let Some(init) = decl.init(self.ast) {
                self.visit_expr(init)?;
            }
        }
        Ok(())
    }

    fn visit_nested_function(&mut self, func: Function<B>) -> CompileResult {
        if func.r#async(self.ast) || func.generator(self.ast) || func.id(self.ast).is_some() {
            return Err(CompileFailure::Bail);
        }
        let body = func.body(self.ast);
        let saved_bindings_len = self.bindings.len();
        self.fn_count += 1;
        self.fn_depth += 1;
        let entry_fn_count = self.fn_count;
        let res = (|| {
            self.visit_params(func.params(self.ast), saved_bindings_len)?;
            for id in body.body(self.ast).iter() {
                let stmt = self.ast.get_node_in_sub_range(id);
                self.visit_stmt(stmt, saved_bindings_len, entry_fn_count)?;
            }
            Ok(())
        })();
        self.bindings.truncate(saved_bindings_len);
        self.fn_depth -= 1;
        res
    }

    fn visit_nested_arrow(&mut self, arrow: ArrowFunctionExpression<B>) -> CompileResult {
        if arrow.r#async(self.ast) {
            return Err(CompileFailure::Bail);
        }
        let saved_bindings_len = self.bindings.len();
        self.fn_count += 1;
        self.fn_depth += 1;
        let entry_fn_count = self.fn_count;
        let res = (|| {
            self.visit_params(arrow.params(self.ast), saved_bindings_len)?;
            match self.ast.arrow_function_body_data(arrow.body(self.ast)) {
                ArrowFunctionBodyData::FunctionBody(body) => {
                    for id in body.body(self.ast).iter() {
                        let stmt = self.ast.get_node_in_sub_range(id);
                        self.visit_stmt(stmt, saved_bindings_len, entry_fn_count)?;
                    }
                    Ok(())
                }
                ArrowFunctionBodyData::Expr(expr) => self.visit_expr(expr),
            }
        })();
        self.bindings.truncate(saved_bindings_len);
        self.fn_depth -= 1;
        res
    }

    fn visit_stmt(
        &mut self,
        mut stmt: Stmt<B>,
        scope_binding_start: usize,
        scope_entry_fn_count: usize,
    ) -> CompileResult {
        loop {
            match self.ast.stmt_data(stmt) {
                StmtData::EmptyStatement(_)
                | StmtData::DebuggerStatement(_)
                | StmtData::BreakStatement(_)
                | StmtData::ContinueStatement(_) => return Ok(()),
                StmtData::ExpressionStatement(es) => {
                    return self.visit_expr(es.expression(self.ast));
                }
                StmtData::Declaration(decl) => match self.ast.decl_data(decl) {
                    DeclData::VariableDeclaration(vd) => {
                        return self.visit_var_decl(vd, scope_binding_start, scope_entry_fn_count);
                    }
                    _ => return Err(CompileFailure::Bail),
                },
                StmtData::BlockStatement(block) => {
                    let saved_len = self.bindings.len();
                    let entry_fn_count = self.fn_count;
                    let mut res = Ok(());
                    for id in block.body(self.ast).iter() {
                        let s = self.ast.get_node_in_sub_range(id);
                        if let Err(e) = self.visit_stmt(s, saved_len, entry_fn_count) {
                            res = Err(e);
                            break;
                        }
                    }
                    self.bindings.truncate(saved_len);
                    return res;
                }
                StmtData::IfStatement(ifs) => {
                    self.visit_expr(ifs.test(self.ast))?;
                    self.visit_stmt(
                        ifs.consequent(self.ast),
                        scope_binding_start,
                        scope_entry_fn_count,
                    )?;
                    if let Some(alt) = ifs.alternate(self.ast) {
                        stmt = alt;
                    } else {
                        return Ok(());
                    }
                }
                StmtData::ForStatement(f) => {
                    let saved_len = self.bindings.len();
                    let entry_fn_count = self.fn_count;
                    let res = (|| {
                        if let Some(init) = f.init(self.ast) {
                            match self.ast.for_statement_init_data(init) {
                                ForStatementInitData::VariableDeclaration(vd) => {
                                    self.visit_var_decl(vd, saved_len, entry_fn_count)?;
                                }
                                ForStatementInitData::Expr(e) => self.visit_expr(e)?,
                            }
                        }
                        if let Some(test) = f.test(self.ast) {
                            self.visit_expr(test)?;
                        }
                        if let Some(update) = f.update(self.ast) {
                            self.visit_expr(update)?;
                        }
                        self.visit_stmt(f.body(self.ast), saved_len, entry_fn_count)
                    })();
                    self.bindings.truncate(saved_len);
                    return res;
                }
                StmtData::WhileStatement(w) => {
                    self.visit_expr(w.test(self.ast))?;
                    return self.visit_stmt(
                        w.body(self.ast),
                        scope_binding_start,
                        scope_entry_fn_count,
                    );
                }
                StmtData::DoWhileStatement(dw) => {
                    self.visit_stmt(dw.body(self.ast), scope_binding_start, scope_entry_fn_count)?;
                    return self.visit_expr(dw.test(self.ast));
                }
                StmtData::ReturnStatement(ret) => {
                    if let Some(arg) = ret.argument(self.ast) {
                        return self.visit_expr(arg);
                    }
                    return Ok(());
                }
                StmtData::ThrowStatement(t) => return self.visit_expr(t.argument(self.ast)),
                _ => return Err(CompileFailure::Bail),
            }
        }
    }

    #[inline]
    fn visit_member(&mut self, mem: MemberExpression<B>) -> CompileResult {
        self.visit_expr(mem.object(self.ast))?;
        if mem.computed(self.ast) {
            match self.ast.property_key_data(mem.property(self.ast)) {
                PropertyKeyData::Expr(e) => self.visit_expr(e),
                PropertyKeyData::IdentifierName(_) => Err(CompileFailure::Bail),
            }
        } else {
            Ok(())
        }
    }

    #[inline]
    fn visit_simple_assign_target(&mut self, target: SimpleAssignmentTarget<B>) -> CompileResult {
        match self.ast.simple_assignment_target_data(target) {
            SimpleAssignmentTargetData::IdentifierReference(ident) => {
                if self.fn_depth > 1 {
                    let name = self.ast.get_utf8(ident.name(self.ast));
                    self.record_ref(name)
                } else {
                    Ok(())
                }
            }
            SimpleAssignmentTargetData::MemberExpression(mem) => self.visit_member(mem),
            _ => Err(CompileFailure::Bail),
        }
    }

    fn visit_expr(&mut self, mut expr: Expr<B>) -> CompileResult {
        loop {
            match self.ast.expr_data(expr) {
                ExprData::NumericLiteral(_)
                | ExprData::StringLiteral(_)
                | ExprData::BooleanLiteral(_)
                | ExprData::NullLiteral(_)
                | ExprData::ThisExpression(_)
                | ExprData::BigIntLiteral(_) => return Ok(()),
                ExprData::IdentifierReference(ident) => {
                    if self.fn_depth > 1 {
                        let name = self.ast.get_utf8(ident.name(self.ast));
                        return self.record_ref(name);
                    }
                    return Ok(());
                }
                ExprData::BinaryExpression(bin) => {
                    self.visit_expr(bin.left(self.ast))?;
                    expr = bin.right(self.ast);
                }
                ExprData::LogicalExpression(log) => {
                    self.visit_expr(log.left(self.ast))?;
                    expr = log.right(self.ast);
                }
                ExprData::UnaryExpression(un) => {
                    if un.operator(self.ast) == UnaryOperator::Delete {
                        return Err(CompileFailure::Bail);
                    }
                    expr = un.argument(self.ast);
                }
                ExprData::UpdateExpression(upd) => {
                    return self.visit_simple_assign_target(upd.argument(self.ast));
                }
                ExprData::AssignmentExpression(assign) => {
                    let AssignmentTargetData::SimpleAssignmentTarget(simple) =
                        self.ast.assignment_target_data(assign.left(self.ast))
                    else {
                        return Err(CompileFailure::Bail);
                    };
                    self.visit_simple_assign_target(simple)?;
                    expr = assign.right(self.ast);
                }
                ExprData::ConditionalExpression(cond) => {
                    self.visit_expr(cond.test(self.ast))?;
                    self.visit_expr(cond.consequent(self.ast))?;
                    expr = cond.alternate(self.ast);
                }
                ExprData::ParenthesizedExpression(p) => expr = p.expression(self.ast),
                ExprData::ChainExpression(c) => expr = c.expression(self.ast),
                ExprData::MemberExpression(mem) => {
                    if mem.computed(self.ast) {
                        self.visit_expr(mem.object(self.ast))?;
                        match self.ast.property_key_data(mem.property(self.ast)) {
                            PropertyKeyData::Expr(e) => expr = e,
                            PropertyKeyData::IdentifierName(_) => return Err(CompileFailure::Bail),
                        }
                    } else {
                        expr = mem.object(self.ast);
                    }
                }
                ExprData::CallExpression(call) => {
                    let args = call.arguments(self.ast);
                    if args.is_empty() {
                        expr = call.callee(self.ast);
                    } else {
                        self.visit_expr(call.callee(self.ast))?;
                        for id in args.iter() {
                            let arg = self.ast.get_node_in_sub_range(id);
                            match self.ast.argument_data(arg) {
                                ArgumentData::Expr(e) => self.visit_expr(e)?,
                                ArgumentData::SpreadElement(sp) => {
                                    self.visit_expr(sp.argument(self.ast))?;
                                }
                            }
                        }
                        return Ok(());
                    }
                }
                ExprData::NewExpression(new_expr) => {
                    let args = new_expr.arguments(self.ast);
                    if args.is_empty() {
                        expr = new_expr.callee(self.ast);
                    } else {
                        self.visit_expr(new_expr.callee(self.ast))?;
                        for id in args.iter() {
                            let arg = self.ast.get_node_in_sub_range(id);
                            match self.ast.argument_data(arg) {
                                ArgumentData::Expr(e) => self.visit_expr(e)?,
                                ArgumentData::SpreadElement(sp) => {
                                    self.visit_expr(sp.argument(self.ast))?;
                                }
                            }
                        }
                        return Ok(());
                    }
                }
                ExprData::ArrayExpression(arr) => {
                    for id in arr.elements(self.ast).iter() {
                        if let Some(arg) = self.ast.get_node_in_sub_range(id) {
                            match self.ast.argument_data(arg) {
                                ArgumentData::Expr(e) => self.visit_expr(e)?,
                                ArgumentData::SpreadElement(sp) => {
                                    self.visit_expr(sp.argument(self.ast))?;
                                }
                            }
                        }
                    }
                    return Ok(());
                }
                ExprData::ObjectExpression(obj) => {
                    for id in obj.properties(self.ast).iter() {
                        let prop = self.ast.get_node_in_sub_range(id);
                        match self.ast.object_property_kind_data(prop) {
                            ObjectPropertyKindData::SpreadElement(sp) => {
                                self.visit_expr(sp.argument(self.ast))?;
                            }
                            ObjectPropertyKindData::ObjectProperty(p) => {
                                if p.computed(self.ast) {
                                    match self.ast.property_key_data(p.key(self.ast)) {
                                        PropertyKeyData::Expr(e) => self.visit_expr(e)?,
                                        PropertyKeyData::IdentifierName(_) => {
                                            return Err(CompileFailure::Bail);
                                        }
                                    }
                                }
                                self.visit_expr(p.value(self.ast))?;
                            }
                        }
                    }
                    return Ok(());
                }
                ExprData::SequenceExpression(seq) => {
                    for id in seq.expressions(self.ast).iter() {
                        let e = self.ast.get_node_in_sub_range(id);
                        self.visit_expr(e)?;
                    }
                    return Ok(());
                }
                ExprData::TemplateLiteral(tpl) => {
                    for id in tpl.expressions(self.ast).iter() {
                        let e = self.ast.get_node_in_sub_range(id);
                        self.visit_expr(e)?;
                    }
                    return Ok(());
                }
                ExprData::TaggedTemplateExpression(tagged) => {
                    self.visit_expr(tagged.tag(self.ast))?;
                    for id in tagged.quasi(self.ast).expressions(self.ast).iter() {
                        let e = self.ast.get_node_in_sub_range(id);
                        self.visit_expr(e)?;
                    }
                    return Ok(());
                }
                ExprData::Function(func) => return self.visit_nested_function(func),
                ExprData::ArrowFunctionExpression(arrow) => return self.visit_nested_arrow(arrow),
                _ => return Err(CompileFailure::Bail),
            }
        }
    }
}

/// Name that ECMA-262 NamedEvaluation gives an anonymous function or class definition.
#[derive(Clone, Debug)]
enum FnName<'a> {
    /// A name known at compile time.
    Static(Cow<'a, str>),
    /// A property key held in register `reg` at run time, combined with a
    /// `FN_NAME_PREFIX_*` prefix by `Instr::SetFunctionName`.
    Key { reg: u16, prefix: u16 },
}

/// Property part of a member assignment target whose reference was evaluated before the
/// value to store.
#[derive(Clone, Copy, Debug)]
enum MemberTargetKey<'a> {
    /// A private name `#name`.
    Private(&'a str),
    /// A property name known at compile time, as an interned string id.
    Static(u32),
    /// A computed property key value held in a register.
    Computed(u16),
}

/// Reference of a member assignment target, evaluated before the value to store.
#[derive(Clone, Copy, Debug)]
enum MemberTargetRef<'a> {
    /// `obj.key`, `obj[key]`, or `obj.#key`, with the object value in `obj`.
    Member { obj: u16, key: MemberTargetKey<'a> },
    /// `super.key` or `super[key]`, with the value of `GetSuperBase` in `base` and the
    /// unconverted key in `key`.
    Super { base: u16, key: u16 },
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

/// A `var`-scoped name found by [`ModuleCompiler::collect_hoisted_vars`].
#[derive(Clone, Copy, Debug)]
struct HoistedVar<'a> {
    name: &'a str,
    /// The binding identifier node.
    node: NodeId,
    captured: bool,
    /// Whether the name is the Annex B.3.2 var binding of a block-level function.
    annex_b: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BindingKind {
    Mutable,
    Const,
    /// A named function expression has a non-strict immutable binding.
    FunctionName,
}

#[derive(Clone, Debug)]
struct LocalBinding<'a> {
    name: Cow<'a, str>,
    storage: VarStorage,
    scope_depth: u32,
    kind: BindingKind,
}

#[derive(Clone, Debug)]
struct LoopContext<'a> {
    label: Option<&'a str>,
    break_jumps: Vec<usize>,
    continue_jumps: Vec<usize>,
    is_switch: bool,
    /// Scope depth that encloses the scopes which `break` and `continue` leave. They dispose
    /// the `using` scopes deeper than this.
    scope_depth: u32,
    /// The context of a labeled statement that is not a loop or `switch`. Only `break label`
    /// targets it; an unlabeled `break` skips it.
    label_only: bool,
    /// Iterator to close when control leaves the loop early.
    iter_close: Option<LoopIterClose>,
}

#[derive(Clone, Copy, Debug)]
struct LoopIterClose {
    iter: u16,
    is_async: bool,
    /// Index in `try_exclusions` of the loop body's exception handler range.
    try_depth: usize,
    /// Scope depth that encloses the loop.
    scope_depth: u32,
}

#[derive(Clone, Copy)]
struct FinallyEntry<B> {
    stmts: SubRange<Stmt<B>>,
    loop_depth: usize,
    try_depth: usize,
    /// Scope depth that encloses the `try` statement.
    scope_depth: u32,
}

#[derive(Clone, Copy)]
struct UsingResource {
    reg: u16,
    is_async: bool,
    start_pc: u32,
}

/// Local bindings and `with` scopes that are hidden while a `finally` block is compiled for
/// a jump out of them. Each local binding keeps its index in `locals`.
struct HiddenScopes<'a> {
    locals: Vec<(usize, LocalBinding<'a>)>,
    withs: Vec<WithScope>,
}

/// The object environment of a `with` statement (ECMA-262 14.11.2).
struct WithScope {
    /// Scope depth of the hidden local binding that holds the binding object. A binding
    /// declared at a smaller depth is outside the `with` statement.
    depth: u32,
    /// Name of the hidden local binding. It is not an identifier, so code cannot refer to it.
    binding: String,
    /// Whether the object holds the variables that direct eval code declared in a function,
    /// not the binding object of a `with` statement. A call of a function that it holds
    /// has an `undefined` this value.
    implicit: bool,
}

struct UsingScope {
    depth: u32,
    /// Length of `try_exclusions` when the scope was created. The `try` statements
    /// at this index or deeper are inside the scope.
    try_depth: usize,
    resources: Vec<UsingResource>,
    exclusions: Vec<(u32, u32)>,
}

/// The `using` disposals that `emit_abrupt_cleanup` has emitted so far.
struct EmittedDisposals {
    /// The scopes at this depth or deeper are disposed.
    below: u32,
    /// For each disposal step, the minimum scope depth that it disposed and the
    /// pc after its code.
    steps: Vec<(u32, u32)>,
}

/// Compiler state that `emit_abrupt_cleanup` removes while it emits cleanup code
/// and restores afterwards.
struct PoppedCleanup<'a, B> {
    finallies: Vec<FinallyEntry<B>>,
    unwinds: Vec<ReturnUnwindEntry>,
    loops: Vec<LoopContext<'a>>,
}

struct ReturnUnwindEntry {
    ret_reg: u16,
    scope_depth: u32,
    is_finally: bool,
    exit_jumps: Vec<usize>,
}

struct ColdFnStacks<B> {
    finally_stack: Vec<FinallyEntry<B>>,
    try_exclusions: Vec<Vec<(u32, u32)>>,
    return_unwind_stack: Vec<ReturnUnwindEntry>,
    using_scopes: Vec<UsingScope>,
    /// Object environments of the `with` statements whose bodies are being compiled in this
    /// function, outermost first.
    with_scopes: Vec<WithScope>,
    /// For a derived class constructor that contains arrow functions, the synthetic binding
    /// that holds the constructor function. The constructor then also keeps its `this` value
    /// in the `<this>` binding and its `new.target` value in the `<new.target>` binding, so
    /// that its arrow functions can read `this` and call `super()`.
    derived_ctor_fn_var: Option<String>,
    /// The hidden binding that holds the object with the variables that direct eval code
    /// declares in this function (see [`ModuleCompiler::declare_eval_var_object`]).
    eval_vars: Option<String>,
    /// The number of locals that belong to the parameter environment, when the function has
    /// parameter expressions and eval variables. The body then has a separate variable
    /// environment, so these bindings are not the ones that eval code declares.
    param_env_locals: Option<usize>,
    /// The names of the imported bindings of eval code that are parameters of a function with
    /// parameter expressions ([`EvalBinding::param`]).
    param_env_names: Vec<String>,
}

impl<B> Default for ColdFnStacks<B> {
    fn default() -> Self {
        Self {
            finally_stack: Vec::new(),
            try_exclusions: Vec::new(),
            return_unwind_stack: Vec::new(),
            using_scopes: Vec::new(),
            with_scopes: Vec::new(),
            derived_ctor_fn_var: None,
            eval_vars: None,
            param_env_locals: None,
            param_env_names: Vec::new(),
        }
    }
}

#[cold]
#[inline(never)]
fn alloc_cold_fn_stacks<B>() -> Box<ColdFnStacks<B>> {
    Box::new(ColdFnStacks::default())
}

/// Returns the parts of `start..end` that the `exclusions` do not cover.
fn ranges_excluding(start: u32, end: u32, exclusions: &[(u32, u32)]) -> Vec<(u32, u32)> {
    if start >= end {
        return Vec::new();
    }
    let mut excluded: Vec<(u32, u32)> = exclusions
        .iter()
        .filter_map(|&(ex_s, ex_e)| {
            let s = ex_s.max(start);
            let e = ex_e.min(end);
            (s < e).then_some((s, e))
        })
        .collect();
    excluded.sort_unstable();
    let mut ranges = Vec::new();
    let mut cursor = start;
    for (ex_s, ex_e) in excluded {
        if ex_s > cursor {
            ranges.push((cursor, ex_s));
        }
        cursor = cursor.max(ex_e);
    }
    if cursor < end {
        ranges.push((cursor, end));
    }
    ranges
}

struct FunctionBuilder<'a, B> {
    name_str: u32,
    arity: u16,
    length: u16,
    has_rest: bool,
    is_arrow: bool,
    is_generator: bool,
    is_async: bool,
    uses_arguments: bool,
    /// Whether the arguments object of this function is a mapped arguments object: the
    /// function is non-strict, has a simple parameter list, and references `arguments`.
    /// Its parameters are then in local cells, which the arguments object shares.
    mapped_arguments: bool,
    /// Whether the parameters are in local cells, so that the mapped arguments object of
    /// this function can share them.
    param_cells_for_arguments: bool,
    is_top_level: bool,
    code: Vec<Instr>,
    handlers: Vec<ExceptionHandler>,
    return_handlers: Vec<ReturnHandler>,
    ic_count: u32,
    next_reg: u16,
    max_regs: u16,
    num_local_cells: u16,
    captured_params: Vec<(u16, u16)>,
    upvalues: Vec<UpvalueDesc>,
    upvalue_names: Vec<Cow<'a, str>>,
    locals: Vec<LocalBinding<'a>>,
    scope_depth: u32,
    loops: Vec<LoopContext<'a>>,
    /// Lazily allocated stacks for `try`/`finally`, `for-of`, `using`, and `with`.
    cold: Option<Box<ColdFnStacks<B>>>,
    /// Register holding the last top-level expression statement result (for script eval).
    completion_reg: Option<u16>,
    /// Whether the formal parameters of this function are being compiled.
    in_formal_params: bool,
    /// Whether this function evaluates class field initializers.
    is_field_init: bool,
    /// Whether this function is strict mode code.
    strict: bool,
    /// Whether this function, or an arrow function nested in it, reads `this`.
    uses_this: bool,
    /// Whether the bindings of a `for-in` or `for-of` head are being declared. These
    /// bindings are created again in each iteration.
    in_loop_head: bool,
    /// Whether this function is the explicit constructor of a derived class. Its `this`
    /// binding is uninitialized until `super()` runs.
    derived_ctor: bool,
    /// Whether the `this` binding of this derived class constructor is initialized at the
    /// current position, because a top-level statement `super(...)` ran before it.
    this_initialized: bool,
    /// On the fast path, the names of the variables that code of this function resolved to
    /// a global or an enclosing function. A `let` or `const` declaration of one of these names
    /// later in the function means that the reference ran in the temporal dead zone.
    fast_refs: SmallVec<[&'a str; 8]>,
    /// Whether `fast_refs` dropped a name because it was full.
    fast_refs_overflow: bool,
    /// On the fast path, the name of the `let` or `const` binding whose initializer is being
    /// compiled.
    uninit_name: Option<&'a str>,
    /// Whether the code of the initializer in `uninit_name` referenced that binding.
    uninit_hit: Cell<bool>,
}

impl<'a, B> FunctionBuilder<'a, B> {
    fn new(name_str: u32, arity: u16, has_rest: bool, is_arrow: bool, is_top_level: bool) -> Self {
        Self::with_buffers(
            name_str,
            arity,
            has_rest,
            is_arrow,
            is_top_level,
            Vec::new(),
            Vec::new(),
        )
    }

    fn with_buffers(
        name_str: u32,
        arity: u16,
        has_rest: bool,
        is_arrow: bool,
        is_top_level: bool,
        locals: Vec<LocalBinding<'a>>,
        loops: Vec<LoopContext<'a>>,
    ) -> Self {
        let param_regs = arity + u16::from(has_rest);
        Self {
            name_str,
            arity,
            length: arity,
            has_rest,
            is_arrow,
            is_generator: false,
            is_async: false,
            uses_arguments: false,
            mapped_arguments: false,
            param_cells_for_arguments: false,
            is_top_level,
            code: Vec::with_capacity(24),
            handlers: Vec::new(),
            return_handlers: Vec::new(),
            ic_count: 0,
            next_reg: param_regs,
            max_regs: param_regs.max(1),
            num_local_cells: 0,
            captured_params: Vec::new(),
            upvalues: Vec::new(),
            upvalue_names: Vec::new(),
            locals,
            scope_depth: 0,
            loops,
            cold: None,
            completion_reg: None,
            in_formal_params: false,
            is_field_init: false,
            strict: false,
            uses_this: false,
            in_loop_head: false,
            derived_ctor: false,
            this_initialized: false,
            fast_refs: SmallVec::new(),
            fast_refs_overflow: false,
            uninit_name: None,
            uninit_hit: Cell::new(false),
        }
    }

    /// Records, on the fast path, that code of this function referenced the variable `name`
    /// without resolving it to a binding of this function.
    fn note_fast_ref(&mut self, name: &'a str) {
        if self.fast_refs.contains(&name) {
            return;
        }
        if self.fast_refs.len() >= FAST_ANALYZE_LINEAR_LIMIT {
            self.fast_refs_overflow = true;
        } else {
            self.fast_refs.push(name);
        }
    }

    /// Notes that code looked up the local binding `name`. While the initializer of that
    /// binding is compiled, the lookup is a reference in its temporal dead zone.
    #[inline]
    fn note_local_lookup(&self, name: &str) {
        if self.uninit_name == Some(name) {
            self.uninit_hit.set(true);
        }
    }

    #[inline]
    fn cold(&self) -> Option<&ColdFnStacks<B>> {
        self.cold.as_deref()
    }

    #[inline]
    fn cold_mut(&mut self) -> &mut ColdFnStacks<B> {
        if self.cold.is_none() {
            self.cold = Some(alloc_cold_fn_stacks());
        }
        self.cold.as_deref_mut().unwrap()
    }

    #[inline]
    fn derived_ctor_fn_var(&self) -> Option<&str> {
        self.cold().and_then(|c| c.derived_ctor_fn_var.as_deref())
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
        if matches!(
            instr,
            Instr::LoadThis { .. }
                | Instr::GetSuperProp { .. }
                | Instr::GetSuperElem { .. }
                | Instr::GetSuperBase { .. }
                | Instr::DirectEval { .. }
        ) {
            self.uses_this = true;
        }
        let pc = self.code.len();
        self.code.push(instr);
        pc
    }

    #[inline]
    fn current_pc(&self) -> u32 {
        self.code.len() as u32
    }

    fn push_handlers_excluding(
        &mut self,
        start: u32,
        end: u32,
        catch_pc: u32,
        catch_reg: u16,
        exclusions: &[(u32, u32)],
    ) {
        for (try_start, try_end) in ranges_excluding(start, end, exclusions) {
            self.handlers.push(ExceptionHandler {
                try_start,
                try_end,
                catch_pc,
                catch_reg,
            });
        }
    }

    /// Like [`Self::push_handlers_excluding`], for a handler of a return completion.
    fn push_return_handlers_excluding(
        &mut self,
        start: u32,
        end: u32,
        handler_pc: u32,
        ret_reg: u16,
        exclusions: &[(u32, u32)],
    ) {
        for (try_start, try_end) in ranges_excluding(start, end, exclusions) {
            self.return_handlers.push(ReturnHandler {
                try_start,
                try_end,
                handler_pc,
                ret_reg,
            });
        }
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
            _ => panic!("attempted to patch non-jump instruction at pc {jump_pc}"),
        }
    }

    /// Allocates the cell slot of a new captured binding. Inside a loop, the binding's
    /// scope runs once per iteration, so the slot gets a fresh cell each time the
    /// declaration is reached; closures from earlier iterations keep their own cells.
    fn alloc_binding_cell(&mut self) -> VarStorage {
        let slot = self.num_local_cells;
        self.num_local_cells += 1;
        if self.in_loop_head || self.loops.iter().any(|l| !l.is_switch) {
            self.emit(Instr::ReboxLocalCell { slot });
        }
        VarStorage::LocalCell(slot)
    }

    fn declare_local(&mut self, name: Cow<'a, str>, captured: bool) -> VarStorage {
        self.declare_local_with_const(name, captured, false)
    }

    fn declare_local_with_const(
        &mut self,
        name: Cow<'a, str>,
        captured: bool,
        is_const: bool,
    ) -> VarStorage {
        let kind = if is_const {
            BindingKind::Const
        } else {
            BindingKind::Mutable
        };
        self.declare_binding(name, captured, kind)
    }

    fn declare_binding(
        &mut self,
        name: Cow<'a, str>,
        captured: bool,
        kind: BindingKind,
    ) -> VarStorage {
        for b in self.locals.iter().rev() {
            if b.scope_depth != self.scope_depth {
                break;
            }
            if b.name == name {
                return b.storage;
            }
        }
        let storage = if captured {
            self.alloc_binding_cell()
        } else {
            let reg = self.alloc_reg();
            VarStorage::LocalReg(reg)
        };
        self.locals.push(LocalBinding {
            name,
            storage,
            scope_depth: self.scope_depth,
            kind,
        });
        storage
    }

    /// Declares a lexical binding on the single-pass fast path, reusing the
    /// same-scope scan to reject duplicates and scopes exceeding the linear limit.
    ///
    /// The fast path does not model the temporal dead zone, so it gives up when code that was
    /// compiled earlier in the function can have referenced the binding before this
    /// declaration: the code resolved `name` to a global or to an enclosing function, or
    /// the binding hides another binding of this function.
    fn declare_local_fast(
        &mut self,
        name: Cow<'a, str>,
        captured: bool,
        is_const: bool,
    ) -> CompileResult<VarStorage> {
        if self.fast_refs_overflow || self.fast_refs.contains(&name.as_ref()) {
            return Err(CompileFailure::Bail);
        }
        if self.locals.iter().any(|b| b.name == name) {
            return Err(CompileFailure::Bail);
        }
        if self
            .locals
            .iter()
            .rev()
            .take_while(|b| b.scope_depth == self.scope_depth)
            .count()
            >= FAST_ANALYZE_LINEAR_LIMIT
        {
            return Err(CompileFailure::Bail);
        }
        let storage = if captured {
            self.alloc_binding_cell()
        } else {
            let reg = self.alloc_reg();
            VarStorage::LocalReg(reg)
        };
        self.locals.push(LocalBinding {
            name,
            storage,
            scope_depth: self.scope_depth,
            kind: if is_const {
                BindingKind::Const
            } else {
                BindingKind::Mutable
            },
        });
        Ok(storage)
    }

    fn lookup_local(&self, name: &str) -> Option<VarStorage> {
        self.lookup_local_with_depth(name).map(|(s, _)| s)
    }

    fn lookup_local_with_depth(&self, name: &str) -> Option<(VarStorage, u32)> {
        self.note_local_lookup(name);
        for b in self.locals.iter().rev() {
            if b.name == name {
                return Some((b.storage, b.scope_depth));
            }
        }
        None
    }

    fn lookup_local_full(&self, name: &str) -> Option<(VarStorage, u32, BindingKind)> {
        self.note_local_lookup(name);
        for b in self.locals.iter().rev() {
            if b.name == name {
                return Some((b.storage, b.scope_depth, b.kind));
            }
        }
        None
    }

    fn lookup_local_with_const(&self, name: &str) -> Option<(VarStorage, bool)> {
        self.note_local_lookup(name);
        for b in self.locals.iter().rev() {
            if b.name == name {
                return Some((b.storage, b.kind == BindingKind::Const));
            }
        }
        None
    }

    /// Prepends `CoerceThis` to a non-arrow, non-strict function body when it reads `this`
    /// (ECMA-262 OrdinaryCallBindThis), shifting jump targets and handler PCs by 1.
    fn finish_this_binding(&mut self) {
        if !self.is_arrow && !self.strict && self.uses_this {
            self.code.insert(0, Instr::CoerceThis);
            for instr in &mut self.code[1..] {
                match instr {
                    Instr::Jump { target }
                    | Instr::JumpIfFalse { target, .. }
                    | Instr::JumpIfTrue { target, .. }
                    | Instr::JumpIfNullish { target, .. }
                    | Instr::JumpIfNotNullish { target, .. }
                    | Instr::LtJumpFalse { target, .. }
                    | Instr::LeJumpFalse { target, .. }
                    | Instr::LtIntImmJumpFalse { target, .. } => *target += 1,
                    _ => {}
                }
            }
            for h in &mut self.handlers {
                h.try_start += 1;
                h.try_end += 1;
                h.catch_pc += 1;
            }
            for rh in &mut self.return_handlers {
                rh.try_start += 1;
                rh.try_end += 1;
                rh.handler_pc += 1;
            }
        }
    }

    fn lookup_local_is_const(&self, name: &str) -> Option<bool> {
        self.note_local_lookup(name);
        for b in self.locals.iter().rev() {
            if b.name == name {
                return Some(b.kind == BindingKind::Const);
            }
        }
        None
    }

    fn finish(self) -> FunctionProto {
        FunctionProto {
            name_str: self.name_str,
            arity: self.arity,
            length: self.length,
            has_rest: self.has_rest,
            is_arrow: self.is_arrow,
            is_generator: self.is_generator,
            is_async: self.is_async,
            is_method: false,
            is_class_constructor: false,
            uses_arguments: self.uses_arguments,
            mapped_arguments: self.mapped_arguments,
            strict: self.strict,
            num_regs: self.max_regs,
            num_local_cells: self.num_local_cells,
            captured_params: self.captured_params,
            upvalues: self.upvalues,
            ic_count: self.ic_count,
            handlers: self.handlers,
            return_handlers: self.return_handlers,
            source: Default::default(),
            code: self.code,
        }
    }
}

fn placeholder_proto() -> FunctionProto {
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
        num_regs: 0,
        num_local_cells: 0,
        captured_params: Vec::new(),
        upvalues: Vec::new(),
        ic_count: 0,
        handlers: Vec::new(),
        return_handlers: Vec::new(),
        source: Default::default(),
        code: Vec::new(),
    }
}

/// Bit-exact deduplication key for [`ConstValue`].
///
/// Uses `f64::to_bits` for floats so `-0.0` vs `+0.0` and distinct NaN payloads
/// remain distinct pool entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ConstKey {
    Int(i32),
    FloatBits(u64),
    Str(u32),
    Utf16(u32),
    Bool(bool),
    Null,
    Undefined,
    BigInt(u32),
}

impl ConstKey {
    #[inline]
    fn from_const(val: &ConstValue) -> Self {
        match *val {
            ConstValue::Int(v) => Self::Int(v),
            ConstValue::Float(v) => Self::FloatBits(v.to_bits()),
            ConstValue::Str(id) => Self::Str(id),
            ConstValue::Utf16(id) => Self::Utf16(id),
            ConstValue::Bool(b) => Self::Bool(b),
            ConstValue::Null => Self::Null,
            ConstValue::Undefined => Self::Undefined,
            ConstValue::BigInt(id) => Self::BigInt(id),
        }
    }
}

/// Compact bitset of captured [`SymbolId`]s that avoids heap allocation when
/// no symbol with index >= 64 is captured.
struct CapturedSymbols {
    inline: u64,
    overflow: Vec<u64>,
    any: bool,
}

impl CapturedSymbols {
    #[inline]
    fn new() -> Self {
        Self {
            inline: 0,
            overflow: Vec::new(),
            any: false,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        !self.any
    }

    #[inline]
    fn insert(&mut self, id: SymbolId) {
        self.any = true;
        let idx = id.index();
        if idx < 64 {
            self.inline |= 1u64 << idx;
        } else {
            self.insert_overflow(idx);
        }
    }

    #[cold]
    #[inline(never)]
    fn insert_overflow(&mut self, idx: usize) {
        let word = (idx - 64) >> 6;
        let bit = (idx - 64) & 63;
        if word >= self.overflow.len() {
            self.overflow.resize(word + 1, 0);
        }
        self.overflow[word] |= 1u64 << bit;
    }

    #[inline]
    fn contains(&self, id: SymbolId) -> bool {
        let idx = id.index();
        if idx < 64 {
            (self.inline & (1u64 << idx)) != 0
        } else {
            let word = (idx - 64) >> 6;
            let bit = (idx - 64) & 63;
            self.overflow
                .get(word)
                .is_some_and(|&w| (w & (1u64 << bit)) != 0)
        }
    }
}

struct KnownFunctionsMaps<'a> {
    by_sym: FxHashMap<SymbolId, u32>,
    by_name: FxHashMap<&'a str, u32>,
}

/// Top-level immutable function table stored inline for up to
/// [`SMALL_LINEAR_THRESHOLD`] entries before spilling into hash maps.
struct KnownFunctions<'a> {
    inline: [(Option<SymbolId>, &'a str, u32); SMALL_LINEAR_THRESHOLD],
    len: usize,
    overflow: Option<Box<KnownFunctionsMaps<'a>>>,
}

impl<'a> KnownFunctions<'a> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [(None, "", 0); SMALL_LINEAR_THRESHOLD],
            len: 0,
            overflow: None,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn insert(&mut self, sym_id: Option<SymbolId>, name: &'a str, proto_id: u32) {
        if let Some(maps) = self.overflow.as_deref_mut() {
            if let Some(sid) = sym_id {
                maps.by_sym.insert(sid, proto_id);
            }
            maps.by_name.insert(name, proto_id);
            return;
        }
        for entry in &mut self.inline[..self.len] {
            if entry.0 == sym_id && entry.1 == name {
                entry.2 = proto_id;
                return;
            }
        }
        if self.len < SMALL_LINEAR_THRESHOLD {
            self.inline[self.len] = (sym_id, name, proto_id);
            self.len += 1;
        } else {
            self.spill(sym_id, name, proto_id);
        }
    }

    #[cold]
    #[inline(never)]
    fn spill(&mut self, sym_id: Option<SymbolId>, name: &'a str, proto_id: u32) {
        let mut by_sym = FxHashMap::with_capacity_and_hasher(self.len + 1, Default::default());
        let mut by_name = FxHashMap::with_capacity_and_hasher(self.len + 1, Default::default());
        for &(s, n, p) in &self.inline[..self.len] {
            if let Some(sid) = s {
                by_sym.insert(sid, p);
            }
            by_name.insert(n, p);
        }
        if let Some(sid) = sym_id {
            by_sym.insert(sid, proto_id);
        }
        by_name.insert(name, proto_id);
        self.overflow = Some(Box::new(KnownFunctionsMaps { by_sym, by_name }));
    }

    #[inline]
    fn get_by_sym(&self, sym_id: SymbolId) -> Option<u32> {
        if let Some(maps) = self.overflow.as_deref() {
            maps.by_sym.get(&sym_id).copied()
        } else {
            for &(s, _, proto_id) in self.inline[..self.len].iter().rev() {
                if s == Some(sym_id) {
                    return Some(proto_id);
                }
            }
            None
        }
    }

    #[inline]
    fn get_by_name(&self, name: &str) -> Option<u32> {
        if let Some(maps) = self.overflow.as_deref() {
            maps.by_name.get(name).copied()
        } else {
            for &(_, n, proto_id) in self.inline[..self.len].iter().rev() {
                if n == name {
                    return Some(proto_id);
                }
            }
            None
        }
    }
}

/// Top-level `const` global set stored inline for up to
/// [`SMALL_LINEAR_THRESHOLD`] entries before spilling into a hash set.
struct ConstGlobals<'a> {
    inline: [&'a str; SMALL_LINEAR_THRESHOLD],
    len: usize,
    overflow: Option<Box<FxHashSet<&'a str>>>,
}

impl<'a> ConstGlobals<'a> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [""; SMALL_LINEAR_THRESHOLD],
            len: 0,
            overflow: None,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn contains(&self, name: &str) -> bool {
        if let Some(set) = self.overflow.as_deref() {
            set.contains(name)
        } else {
            self.inline[..self.len].contains(&name)
        }
    }

    fn insert(&mut self, name: &'a str) {
        if let Some(set) = self.overflow.as_deref_mut() {
            set.insert(name);
            return;
        }
        if self.inline[..self.len].contains(&name) {
            return;
        }
        if self.len < SMALL_LINEAR_THRESHOLD {
            self.inline[self.len] = name;
            self.len += 1;
        } else {
            self.spill(name);
        }
    }

    #[cold]
    #[inline(never)]
    fn spill(&mut self, name: &'a str) {
        let mut set = FxHashSet::with_capacity_and_hasher(self.len + 1, Default::default());
        for &n in &self.inline[..self.len] {
            set.insert(n);
        }
        set.insert(name);
        self.overflow = Some(Box::new(set));
    }
}

enum SemanticData<'a, 's> {
    Fast(FastState<'a>),
    Full {
        semantic: &'s Semantic<'a>,
        /// Unbranded view of the same AST, used only to read names of `semantic` symbols.
        raw_ast: &'s Ast<'a>,
        captured: CapturedSymbols,
    },
}

#[derive(Default)]
struct ColdModuleState<'a> {
    eval_surrogates: Vec<(usize, u16)>,
    template_sites: Vec<(Vec<u32>, Vec<u32>)>,
    /// Lexically nested class private name tables (`(brand_var, #name -> unique slot_id)`).
    private_scopes: Vec<(String, FxHashMap<&'a str, u32>)>,
    /// Map from imported local identifier -> `(namespace_local_name, exported_name)` for live bindings.
    imported_bindings: FxHashMap<&'a str, (String, Cow<'a, str>)>,
    /// Map from module-level exported local identifier -> exported names for live updates.
    exported_locals: FxHashMap<Cow<'a, str>, Vec<Cow<'a, str>>>,
    /// Static ES module dependencies recorded in source order during compilation.
    module_deps: Vec<ModuleDep>,
    /// Static import and export entries of a module.
    module_record: ModuleRecord,
    /// Name nodes of function declarations already instantiated at the start of their
    /// block, which their statement only re-evaluates for Annex B.3.2.
    hoisted_block_fns: FxHashSet<NodeId>,
    /// Identifier nodes of the references to `let`, `const`, and `class` bindings that can run
    /// while the binding is in its temporal dead zone. Each one gets a `CheckTdz`.
    tdz_refs: FxHashSet<NodeId>,
    /// Binding identifier nodes of the lexical declarations whose bindings are created
    /// uninitialized before the declaration runs (see [`ModuleCompiler::predeclare_tdz_binding`]).
    tdz_bindings: FxHashSet<NodeId>,
    /// `with` scopes that contain a function, a class, or a static block, whose code can
    /// capture the binding object. Computed when the first `with` statement is compiled.
    with_closure_scopes: Option<FxHashSet<ScopeId>>,
    /// Identifier nodes of the references to a parameter that run before the parameter is
    /// initialized: references in the same parameter or an earlier one, outside nested
    /// functions. Each one throws a `ReferenceError`.
    param_tdz_refs: FxHashSet<NodeId>,
    /// The [`ArgumentsUse`] of each function scope index whose code references the implicit
    /// `arguments` object of the function. It is collected on first use.
    arguments_fn_scopes: Option<FxHashMap<usize, ArgumentsUse>>,
    /// The function scope indexes whose code contains a direct eval call that is not strict
    /// mode code. Such a call declares its `var` bindings in the function. It is collected on
    /// first use.
    eval_var_fn_scopes: Option<FxHashSet<usize>>,
    /// The scope and the source position of each reference to `eval`. A direct eval call can
    /// use any binding that is visible at the call. It is collected on first use.
    eval_refs: Option<Vec<(ScopeId, u32)>>,
    /// Set while the explicit constructor of a derived class is being compiled, to its
    /// [`ColdFnStacks::derived_ctor_fn_var`]. The constructor's builder takes it.
    pending_derived_ctor: Option<Option<String>>,
}

#[cold]
#[inline(never)]
fn alloc_cold_module_state<'a>() -> Box<ColdModuleState<'a>> {
    Box::new(ColdModuleState::default())
}

struct ModuleCompiler<'a, 's, B> {
    ast: &'a Ast<'a, B>,
    semantic: SemanticData<'a, 's>,
    strings: Vec<Cow<'a, str>>,
    string_map: FxHashMap<Cow<'a, str>, u32>,
    constants: Vec<ConstValue>,
    const_map: FxHashMap<ConstKey, u32>,
    functions: Vec<FunctionProto>,
    fn_stack: Vec<FunctionBuilder<'a, B>>,
    recycled_locals: Vec<LocalBinding<'a>>,
    recycled_loops: Vec<LoopContext<'a>>,
    /// Whether the program contains any hoisting `var` declaration.
    has_any_var: bool,
    /// Number of function scopes in the semantic model (capacity hint).
    fn_scope_count: usize,
    /// Top-level immutable function declarations (`SymbolId` / name -> `proto_id`)
    /// eligible for direct `CallKnown` dispatch.
    known_functions: KnownFunctions<'a>,
    /// Top-level `const` bindings that throw TypeError on reassignment.
    const_globals: ConstGlobals<'a>,
    next_private_slot: u32,
    /// Whether this compilation unit is an ES Module.
    is_module: bool,
    /// Counter for synthetic module namespace locals.
    next_ns_id: u32,
    /// Counter for synthetic compiler-internal locals (computed class keys, private brands).
    next_synth_id: u32,
    /// Number of classes being compiled. All parts of a class are strict mode code.
    class_depth: u32,
    /// Whether the fast path compiled a reference to `arguments` in an arrow function,
    /// which needs the full path.
    fast_arrow_arguments: bool,
    /// Whether this compilation unit is eval code (ECMA-262 PerformEval).
    is_eval: bool,
    /// Whether the first directive of the source is the `'use strict'` directive that
    /// [`compile_direct_eval_source`] adds for strict eval code. That directive is not
    /// part of the eval code, so it does not give the completion value of the script.
    added_strict_directive: bool,
    /// Whether this compilation unit is non-strict eval code from a direct eval call whose
    /// variable environment is a function's ([`DirectEvalContext::function_var_env`]). Its `var`
    /// and function declarations are bindings of the function, held by the variable object
    /// of the call site.
    eval_in_function: bool,
    /// Whether the code references an identifier named `eval`.
    has_eval_ref: bool,
    /// The bindings around the direct eval call of this eval code. The main function
    /// of the code has them as upvalues.
    eval_bindings: Vec<EvalBinding>,
    /// The names of the bindings in `eval_bindings` that are in the variable environment of
    /// the function that contains the call.
    eval_own_names: Vec<String>,
    /// The export names of the bindings in `eval_bindings` that a module exports. An
    /// assignment of the eval code to such a binding updates the exports.
    eval_exports: FxHashMap<String, Vec<String>>,
    /// The highest [`EvalBinding::level`] of `eval_bindings`. The scope depths of the main
    /// function of the eval code start above it, and the levels of the functions of the code
    /// are above it.
    eval_level_base: u32,
    /// Whether the top-level code of this eval code keeps its declarations in its own
    /// environment. Its `let`, `const`, and `class` declarations are always there, and its
    /// `var` and function declarations are there when `local_var_env` is set.
    eval_top_scope: bool,
    /// Whether this eval code is strict mode code, which keeps its `var` and function
    /// declarations in its own variable environment.
    local_var_env: bool,
    /// Number of `with` statements whose bodies are being compiled, in all functions of
    /// `fn_stack`. While it is zero, no identifier reference can resolve to an object
    /// environment.
    active_withs: u32,
    /// Lazily allocated state for modules, private fields, template sites, TDZ, and `with`.
    cold: Option<Box<ColdModuleState<'a>>>,
    /// Source text that the spans of the AST index into, or `""` when the module keeps no
    /// source text (see [`CompiledModule::source`]).
    source: &'a str,
}

impl<'a, 's, B: Copy> ModuleCompiler<'a, 's, B> {
    fn new_fast(ast: &'a Ast<'a, B>, fn_scope_count: usize) -> Self {
        Self {
            ast,
            semantic: SemanticData::Fast(FastState::new()),
            strings: Vec::with_capacity(16),
            string_map: FxHashMap::default(),
            constants: Vec::new(),
            const_map: FxHashMap::default(),
            functions: Vec::with_capacity(1 + fn_scope_count),
            fn_stack: Vec::with_capacity((fn_scope_count + 1).min(4)),
            recycled_locals: Vec::new(),
            recycled_loops: Vec::new(),
            has_any_var: false,
            fn_scope_count,
            known_functions: KnownFunctions::new(),
            const_globals: ConstGlobals::new(),
            next_private_slot: 1,
            is_module: false,
            next_ns_id: 0,
            next_synth_id: 0,
            class_depth: 0,
            fast_arrow_arguments: false,
            is_eval: false,
            added_strict_directive: false,
            eval_in_function: false,
            has_eval_ref: false,
            eval_bindings: Vec::new(),
            eval_own_names: Vec::new(),
            eval_exports: FxHashMap::default(),
            eval_level_base: 0,
            eval_top_scope: false,
            local_var_env: false,
            active_withs: 0,
            cold: None,
            source: "",
        }
    }

    fn new(
        ast: &'a Ast<'a, B>,
        raw_ast: &'s Ast<'a>,
        semantic: &'s Semantic<'a>,
        is_module: bool,
        is_eval: bool,
    ) -> Self {
        // The top-level lexical declarations of a module or of eval code are local bindings.
        let (captured_symbols, has_any_var, has_eval_ref) =
            analyze_symbols(semantic, raw_ast, is_module || is_eval);
        let fn_scope_count = semantic
            .iter_scopes()
            .filter(|entry| entry.scope.kind == swc_next_ecma_semantic::scope::ScopeKind::Function)
            .count();
        Self {
            ast,
            semantic: SemanticData::Full {
                semantic,
                raw_ast,
                captured: captured_symbols,
            },
            strings: Vec::with_capacity(16),
            string_map: FxHashMap::default(),
            constants: Vec::new(),
            const_map: FxHashMap::default(),
            functions: Vec::with_capacity(1 + usize::from(is_module) + fn_scope_count),
            fn_stack: Vec::with_capacity((fn_scope_count + 1).min(4)),
            recycled_locals: Vec::new(),
            recycled_loops: Vec::new(),
            has_any_var,
            fn_scope_count,
            known_functions: KnownFunctions::new(),
            const_globals: ConstGlobals::new(),
            next_private_slot: 1,
            is_module,
            next_ns_id: 0,
            next_synth_id: 0,
            class_depth: 0,
            fast_arrow_arguments: false,
            is_eval: false,
            added_strict_directive: false,
            eval_in_function: false,
            has_eval_ref,
            eval_bindings: Vec::new(),
            eval_own_names: Vec::new(),
            eval_exports: FxHashMap::default(),
            eval_level_base: 0,
            eval_top_scope: false,
            local_var_env: false,
            active_withs: 0,
            cold: None,
            source: "",
        }
    }

    #[inline]
    fn cold_mut(&mut self) -> &mut ColdModuleState<'a> {
        if self.cold.is_none() {
            self.cold = Some(alloc_cold_module_state());
        }
        self.cold.as_deref_mut().unwrap()
    }

    #[inline]
    fn has_imported_binding(&self, name: &str) -> bool {
        self.cold.as_deref().is_some_and(|c| {
            !c.imported_bindings.is_empty() && c.imported_bindings.contains_key(name)
        })
    }

    #[inline]
    fn get_imported_binding(&self, name: &str) -> Option<(String, Cow<'a, str>)> {
        let cold = self.cold.as_deref()?;
        if cold.imported_bindings.is_empty() {
            return None;
        }
        cold.imported_bindings.get(name).cloned()
    }

    #[inline]
    fn is_exported_local(&self, name: &str) -> bool {
        self.cold
            .as_deref()
            .is_some_and(|c| !c.exported_locals.is_empty() && c.exported_locals.contains_key(name))
    }

    #[inline]
    fn reserve_proto(&mut self) -> u32 {
        let id = self.functions.len() as u32;
        self.functions.push(placeholder_proto());
        id
    }

    #[inline]
    fn is_fast(&self) -> bool {
        matches!(self.semantic, SemanticData::Fast(_))
    }

    #[inline]
    fn is_captured(&self, raw_id: NodeId) -> bool {
        match &self.semantic {
            SemanticData::Fast(fast) => {
                !fast.captured.is_empty() && fast.captured.contains(&raw_id)
            }
            SemanticData::Full {
                semantic, captured, ..
            } => {
                !captured.is_empty()
                    && semantic
                        .symbol_of(raw_id)
                        .is_some_and(|s| captured.contains(s))
            }
        }
    }

    fn scan_fast_fn_captures(
        &mut self,
        params: FormalParameters<B>,
        body: FastFnBody<B>,
    ) -> CompileResult {
        let SemanticData::Fast(fast) = &mut self.semantic else {
            return Ok(());
        };
        FastCaptureScanner::scan(self.ast, params, body, &mut fast.captured)
    }

    fn is_symbol_captured(&self, sym: SymbolId) -> bool {
        match &self.semantic {
            SemanticData::Fast(_) => false,
            SemanticData::Full { captured, .. } => !captured.is_empty() && captured.contains(sym),
        }
    }

    /// Returns the `var`-scoped binding that Annex B.3.2 links to the block-level function
    /// declaration named `id`, or `None` when the declaration is not eligible (strict code,
    /// generators, async functions, or a conflicting lexical or parameter binding).
    fn annex_b_companion(&self, id: BindingIdentifier<B>) -> Option<SymbolId> {
        let SemanticData::Full { semantic, .. } = &self.semantic else {
            return None;
        };
        let lexical = semantic.symbol_of(id.node_id().into_raw())?;
        semantic.linked_symbols(lexical).find(|&sym| {
            sym != lexical
                && semantic
                    .scope(semantic.scope_of_symbol(sym))
                    .kind
                    .is_hoist_target()
        })
    }

    fn push_builder(
        &mut self,
        name_str: u32,
        arity: u16,
        has_rest: bool,
        is_arrow: bool,
        is_top_level: bool,
    ) -> &mut FunctionBuilder<'a, B> {
        let locals = std::mem::take(&mut self.recycled_locals);
        let loops = std::mem::take(&mut self.recycled_loops);
        let mut builder = FunctionBuilder::with_buffers(
            name_str,
            arity,
            has_rest,
            is_arrow,
            is_top_level,
            locals,
            loops,
        );
        builder.strict = self.is_module
            || self.class_depth > 0
            || self.fn_stack.last().is_some_and(|parent| parent.strict);
        self.fn_stack.push(builder);
        self.fn_stack.last_mut().unwrap()
    }

    fn pop_builder(&mut self) -> FunctionProto {
        let mut builder = self.fn_stack.pop().unwrap();
        // An arrow function reads the `this` of its enclosing function.
        if builder.is_arrow
            && builder.uses_this
            && let Some(parent) = self.fn_stack.last_mut()
        {
            parent.uses_this = true;
        }
        if builder.locals.capacity() > self.recycled_locals.capacity() {
            builder.locals.clear();
            self.recycled_locals = std::mem::take(&mut builder.locals);
        }
        if builder.loops.capacity() > self.recycled_loops.capacity() {
            builder.loops.clear();
            self.recycled_loops = std::mem::take(&mut builder.loops);
        }
        builder.finish()
    }

    fn resolve_private_slot(&self, name: &str) -> Option<(String, u32)> {
        let cold = self.cold.as_deref()?;
        for (brand_var, scope) in cold.private_scopes.iter().rev() {
            if let Some(&slot) = scope.get(name) {
                return Some((brand_var.clone(), slot));
            }
        }
        None
    }

    fn resolve_private_or_err(&self, pname: &str) -> CompileResult<(String, u32)> {
        self.resolve_private_slot(pname).ok_or_else(|| {
            CompileFailure::error(format!(
                "SyntaxError: Private field '#{pname}' must be declared in an enclosing class"
            ))
        })
    }

    fn alloc_private_slot(&mut self, name: &'a str) -> u32 {
        let id = self.next_private_slot;
        self.next_private_slot += 1;
        if let Some(cold) = self.cold.as_deref_mut()
            && let Some((_, top)) = cold.private_scopes.last_mut()
        {
            top.insert(name, id);
        }
        id
    }

    /// Returns the `Instr::DefinePrivate` kind of the private method or accessor `md`.
    fn private_method_kind(&self, md: MethodDefinition<B>) -> u8 {
        match md.kind(self.ast) {
            MethodDefinitionKind::Get => PRIVATE_KIND_GET,
            MethodDefinitionKind::Set => PRIVATE_KIND_SET,
            _ => PRIVATE_KIND_METHOD,
        }
    }

    fn emit_define_private(&mut self, obj: u16, pname: &str, val: u16, kind: u8) {
        let (brand_var, slot_id) = self.resolve_private_slot(pname).unwrap();
        self.emit_define_private_slot(obj, &brand_var, slot_id, val, kind);
    }

    /// Defines the private element in the slot `slot_id` of the brand in the binding
    /// `brand_var` on `obj`.
    fn emit_define_private_slot(
        &mut self,
        obj: u16,
        brand_var: &str,
        slot_id: u32,
        val: u16,
        kind: u8,
    ) {
        let save = self.cur().next_reg;
        let brand = self.cur_mut().alloc_reg();
        self.emit_load_lexical_var(brand, brand_var);
        self.cur_mut().emit(Instr::DefinePrivate {
            obj,
            brand,
            slot_id,
            val,
            kind,
        });
        self.cur_mut().next_reg = save;
    }

    fn emit_get_private(&mut self, dst: u16, obj: u16, pname: &str) -> CompileResult {
        let (brand_var, slot_id) = self.resolve_private_or_err(pname)?;
        let save = self.cur().next_reg;
        let brand = self.cur_mut().alloc_reg();
        self.emit_load_lexical_var(brand, &brand_var);
        self.cur_mut().emit(Instr::GetPrivate {
            dst,
            obj,
            brand,
            slot_id,
        });
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn emit_set_private(&mut self, obj: u16, pname: &str, val: u16) -> CompileResult {
        let (brand_var, slot_id) = self.resolve_private_or_err(pname)?;
        let save = self.cur().next_reg;
        let brand = self.cur_mut().alloc_reg();
        self.emit_load_lexical_var(brand, &brand_var);
        self.cur_mut().emit(Instr::SetPrivate {
            obj,
            brand,
            slot_id,
            val,
        });
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn emit_has_private(&mut self, dst: u16, obj: u16, pname: &str) -> CompileResult {
        let (brand_var, slot_id) = self.resolve_private_or_err(pname)?;
        let save = self.cur().next_reg;
        let brand = self.cur_mut().alloc_reg();
        self.emit_load_lexical_var(brand, &brand_var);
        self.cur_mut().emit(Instr::HasPrivate {
            dst,
            obj,
            brand,
            slot_id,
        });
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn is_const_binding(&self, name: &str) -> bool {
        for fb in self.fn_stack.iter().rev() {
            if let Some(is_c) = fb.lookup_local_is_const(name) {
                return is_c;
            }
        }
        !self.const_globals.is_empty() && self.const_globals.contains(name)
    }

    #[cold]
    #[inline(never)]
    fn spill_string_map(&mut self) {
        self.string_map.reserve(self.strings.len());
        for (idx, existing) in self.strings.iter().enumerate() {
            self.string_map.insert(existing.clone(), idx as u32);
        }
    }

    fn intern_str(&mut self, s: &'a str) -> u32 {
        if self.string_map.is_empty() {
            for (idx, existing) in self.strings.iter().enumerate() {
                if existing.as_ref() == s {
                    return idx as u32;
                }
            }
            let id = self.strings.len() as u32;
            self.strings.push(Cow::Borrowed(s));
            if self.strings.len() > STRING_POOL_LINEAR_THRESHOLD {
                self.spill_string_map();
            }
            id
        } else if let Some(&id) = self.string_map.get(s) {
            id
        } else {
            let id = self.strings.len() as u32;
            self.strings.push(Cow::Borrowed(s));
            self.string_map.insert(Cow::Borrowed(s), id);
            id
        }
    }

    fn intern_cow(&mut self, s: Cow<'a, str>) -> u32 {
        if self.string_map.is_empty() {
            let s_ref = s.as_ref();
            for (idx, existing) in self.strings.iter().enumerate() {
                if existing.as_ref() == s_ref {
                    return idx as u32;
                }
            }
            let id = self.strings.len() as u32;
            self.strings.push(s);
            if self.strings.len() > STRING_POOL_LINEAR_THRESHOLD {
                self.spill_string_map();
            }
            id
        } else if let Some(&id) = self.string_map.get(s.as_ref()) {
            id
        } else {
            let id = self.strings.len() as u32;
            self.string_map.insert(s.clone(), id);
            self.strings.push(s);
            id
        }
    }

    fn add_const(&mut self, val: ConstValue) -> u32 {
        let key = ConstKey::from_const(&val);
        if self.const_map.is_empty() {
            for (idx, existing) in self.constants.iter().enumerate() {
                if ConstKey::from_const(existing) == key {
                    return idx as u32;
                }
            }
            let id = self.constants.len() as u32;
            self.constants.push(val);
            if self.constants.len() > CONST_POOL_LINEAR_THRESHOLD {
                self.const_map.reserve(self.constants.len());
                for (idx, c) in self.constants.iter().enumerate() {
                    self.const_map.insert(ConstKey::from_const(c), idx as u32);
                }
            }
            id
        } else if let Some(&id) = self.const_map.get(&key) {
            id
        } else {
            let id = self.constants.len() as u32;
            self.constants.push(val);
            self.const_map.insert(key, id);
            id
        }
    }

    fn cur(&self) -> &FunctionBuilder<'a, B> {
        self.fn_stack.last().expect("active function builder")
    }

    fn cur_mut(&mut self) -> &mut FunctionBuilder<'a, B> {
        self.fn_stack.last_mut().expect("active function builder")
    }

    fn finish(self) -> CompiledModule {
        debug_assert!(self.functions.iter().all(|f| !f.code.is_empty()));
        let (module_record, template_sites, module_deps) = match self.cold {
            Some(cold) => (cold.module_record, cold.template_sites, cold.module_deps),
            None => (ModuleRecord::default(), Vec::new(), Vec::new()),
        };
        CompiledModule {
            source: self.source.to_owned(),
            module_record,
            strings: self.strings.into_iter().map(Cow::into_owned).collect(),
            constants: self.constants,
            functions: self.functions,
            template_sites,
            module_deps,
        }
    }

    /// Records the source text for `Function.prototype.toString`.
    fn set_source(&mut self, source: &'a str) {
        self.source = source;
    }

    /// Records that the source text of the function `proto_id` is the range `span`.
    fn set_function_source(&mut self, proto_id: u32, span: Span) {
        if !self.source.is_empty() {
            self.functions[proto_id as usize].source = SourceRange {
                start: span.start,
                end: span.end,
            };
        }
    }

    /// Records that the code is the eval code of a call with the static context `eval_ctx`,
    /// or of an indirect eval call when it is the default context.
    fn set_eval_context(
        &mut self,
        eval_ctx: Option<&DirectEvalContext>,
        unpaired: &[(usize, u16)],
    ) {
        if !unpaired.is_empty() {
            self.cold_mut().eval_surrogates = unpaired.to_vec();
        }
        self.is_eval = eval_ctx.is_some();
        self.added_strict_directive = eval_ctx.is_some_and(|ctx| ctx.strict);
        self.eval_in_function = eval_ctx.is_some_and(|ctx| ctx.function_var_env);
        if let Some(ctx) = eval_ctx {
            self.eval_bindings = ctx.bindings.clone();
            self.eval_exports = ctx
                .bindings
                .iter()
                .filter(|b| !b.exports.is_empty())
                .map(|b| (b.name.clone(), b.exports.clone()))
                .collect();
            self.eval_level_base = ctx.bindings.iter().map(|b| b.level).max().unwrap_or(0);
        }
    }

    /// Marks the references of this eval code to the bindings around its direct eval call as
    /// uses that can run in the temporal dead zone of the binding, because the code cannot
    /// tell whether the call ran before the binding was initialized.
    fn mark_eval_tdz_refs(&mut self) {
        let SemanticData::Full {
            semantic, raw_ast, ..
        } = &self.semantic
        else {
            return;
        };
        let (semantic, raw_ast) = (*semantic, *raw_ast);
        let nodes: Vec<NodeId> = {
            let names: FxHashSet<&str> = self
                .eval_bindings
                .iter()
                .filter(|b| {
                    matches!(b.kind, EvalBindingKind::Mutable | EvalBindingKind::Const)
                        && b.name != "arguments"
                })
                .map(|b| b.name.as_str())
                .collect();
            if names.is_empty() {
                return;
            }
            semantic
                .iter_references()
                .filter(|entry| {
                    entry.reference.symbol.is_none()
                        && names.contains(raw_ast.get_utf8(entry.reference.name))
                })
                .map(|entry| entry.reference.node)
                .collect()
        };
        self.cold_mut().tdz_refs.extend(nodes);
    }

    /// Binds the bindings around the direct eval call of this eval code in its main function
    /// as upvalues, and its object environments as `with` scopes. The closure that runs the
    /// code has the cells of the bindings as upvalues.
    fn bind_eval_bindings(&mut self) {
        let bindings = std::mem::take(&mut self.eval_bindings);
        for (i, binding) in bindings.into_iter().enumerate() {
            let idx = i as u16;
            let name: Cow<'a, str> = Cow::Owned(binding.name.clone());
            let kind = match binding.kind {
                EvalBindingKind::Mutable => BindingKind::Mutable,
                EvalBindingKind::Const | EvalBindingKind::VarObject => BindingKind::Const,
                EvalBindingKind::FunctionName => BindingKind::FunctionName,
            };
            let builder = self.cur_mut();
            builder.upvalues.push(UpvalueDesc {
                is_local: false,
                index: idx,
            });
            builder.upvalue_names.push(name.clone());
            builder.locals.push(LocalBinding {
                name,
                storage: VarStorage::Upvalue(idx),
                scope_depth: binding.level,
                kind,
            });
            if binding.kind == EvalBindingKind::VarObject {
                // The variable objects of the functions of this code must not get the name of
                // an inherited one: the call of a nested eval resolves them by name.
                let taken = binding
                    .name
                    .strip_prefix("%evalvars")
                    .and_then(|n| n.parse::<u32>().ok());
                if let Some(taken) = taken {
                    self.next_synth_id = self.next_synth_id.max(taken + 1);
                }
                let builder = self.cur_mut();
                let cold = builder.cold_mut();
                cold.with_scopes.push(WithScope {
                    depth: binding.level,
                    binding: binding.name.clone(),
                    implicit: true,
                });
                if binding.own {
                    cold.eval_vars = Some(binding.name.clone());
                }
                self.active_withs += 1;
            }
            if binding.own {
                self.eval_own_names.push(binding.name);
            } else if binding.param {
                self.cur_mut().cold_mut().param_env_names.push(binding.name);
            }
        }
    }

    /// EvalDeclarationInstantiation for eval code whose variable environment is a function
    /// (see [`Self::eval_in_function`]): creates a binding in the variable object of the call
    /// for each `var` and function declaration of the code that the function does not already
    /// bind. The binding starts as `undefined`, and the code assigns function objects to it.
    fn declare_eval_function_vars(&mut self, decls: &GlobalDeclarations) {
        let Some(var_object) = self.cur().cold().and_then(|c| c.eval_vars.clone()) else {
            return;
        };
        let new_names: Vec<&String> = decls
            .functions
            .iter()
            .chain(&decls.vars)
            .chain(&decls.annex_b_functions)
            .filter(|name| !self.eval_own_names.contains(name))
            .collect();
        if new_names.is_empty() {
            return;
        }
        // The new bindings hide the bindings of outer functions with the same names.
        let base = self.eval_level_base;
        self.cur_mut().locals.retain(|binding| {
            binding.scope_depth > base || !new_names.iter().any(|name| **name == *binding.name)
        });
        let save = self.cur().next_reg;
        let obj = self.cur_mut().alloc_reg();
        let key = self.cur_mut().alloc_reg();
        let present = self.cur_mut().alloc_reg();
        let undef = self.cur_mut().alloc_reg();
        self.emit_load_lexical_var(obj, &var_object);
        for name in new_names {
            let name_id = self.intern_cow(Cow::Owned(name.clone()));
            let idx = self.add_const(ConstValue::Str(name_id));
            self.cur_mut().emit(Instr::LoadConst { dst: key, idx });
            self.cur_mut().emit(Instr::In {
                dst: present,
                lhs: key,
                rhs: obj,
            });
            let skip = self.cur_mut().emit(Instr::JumpIfTrue {
                cond: present,
                target: 0,
            });
            self.cur_mut().emit(Instr::LoadUndef { dst: undef });
            let ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::SetProp {
                obj,
                key: name_id,
                val: undef,
                ic,
            });
            let end = self.cur().current_pc();
            self.cur_mut().patch_jump(skip, end);
        }
        self.cur_mut().next_reg = save;
    }

    /// Whether a `var` declaration of `name` in eval code declares a binding of the function
    /// that contains the eval call (see [`Self::eval_in_function`]). The binding is in the
    /// function or in the variable object of the call, so the declaration assigns to the
    /// reference that the name resolves to and creates no binding.
    fn eval_var_is_function_binding(&self, name: &str) -> bool {
        self.eval_in_function
            && self.fn_stack.len() == 1
            && self
                .cur()
                .lookup_local_with_depth(name)
                .is_none_or(|(_, depth)| depth <= self.eval_level_base)
    }

    fn compile_program(&mut self, program: Program<B>) -> CompileResult {
        let main_name = self.intern_str("<main>");
        let _ = self.reserve_proto(); // reserve proto_id 0
        let is_module = self.is_module;
        let strict = self.has_use_strict(program.directives(self.ast));
        let body_stmts = program.body(self.ast);
        if self.is_eval {
            // Eval code has its own lexical environment (ECMA-262 PerformEval), and strict eval
            // code also has its own variable environment.
            if self.is_fast() {
                if strict || self.has_top_level_lexical_decl(body_stmts) {
                    return Err(CompileFailure::Bail);
                }
            } else {
                self.eval_top_scope = true;
                self.local_var_env = strict;
                // Strict eval code has its own variable environment, also when the call site
                // does not.
                self.eval_in_function &= !strict;
            }
        }
        let eval_top_scope = self.eval_top_scope;
        let main_depth = if is_module {
            1
        } else if eval_top_scope {
            self.eval_level_base + 1
        } else {
            0
        };
        let builder = self.push_builder(main_name, 0, false, false, true);
        builder.strict |= strict;
        builder.scope_depth = main_depth;
        self.mark_eval_tdz_refs();
        self.bind_eval_bindings();
        let builder = self.cur_mut();
        let comp_reg = builder.alloc_reg();
        builder.emit(Instr::LoadUndef { dst: comp_reg });
        builder.completion_reg = Some(comp_reg);
        if !is_module {
            self.compile_directive_completion(program.directives(self.ast), comp_reg);
        }

        // Pre-scan module exports so live updates know which local names are exported.
        if self.is_module {
            self.prescan_module_exports(body_stmts);
            self.collect_module_record(body_stmts);
        }

        // Pass 1: Pre-reserve proto_ids for top-level (and exported) function declarations.
        // The last field is the inferred name of an anonymous `export default function`.
        type HoistedFn<'a, B> = (Function<B>, u32, &'a str, Option<&'static str>);
        let mut hoisted_fns: SmallVec<[HoistedFn<'a, B>; 16]> = SmallVec::new();
        for id in body_stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            let (func_opt, default_export_name) = match self.ast.stmt_data(stmt) {
                StmtData::Declaration(decl) => match self.ast.decl_data(decl) {
                    DeclData::Function(f) => (Some(f), None),
                    _ => (None, None),
                },
                StmtData::ExportNamedDeclaration(exp) => match exp.declaration(self.ast) {
                    Some(decl) => match self.ast.decl_data(decl) {
                        DeclData::Function(f) => (Some(f), None),
                        _ => (None, None),
                    },
                    None => (None, None),
                },
                StmtData::ExportDefaultDeclaration(exp) => {
                    match self
                        .ast
                        .export_default_declaration_kind_data(exp.declaration(self.ast))
                    {
                        ExportDefaultDeclarationKindData::Function(f) => (Some(f), Some("default")),
                        _ => (None, None),
                    }
                }
                _ => (None, None),
            };
            if let Some(func) = func_opt {
                if let Some(id) = func.id(self.ast) {
                    let name = self.ast.get_utf8(id.name(self.ast));
                    if let SemanticData::Fast(fast) = &mut self.semantic {
                        if func.generator(self.ast) || func.r#async(self.ast) {
                            return Err(CompileFailure::Bail);
                        }
                        fast.insert_top_binding(name)?;
                    }
                    let proto_id = self.reserve_proto();

                    // Eligible for CallKnown if script top-level & never written to.
                    // On the fast path, speculatively register every top-level function
                    // and bail if any global write targets a registered name. A function of
                    // full-path eval code can capture the lexical bindings of the eval code,
                    // which `CallKnown` does not provide.
                    if !self.is_module
                        && !self.eval_top_scope
                        && !func.generator(self.ast)
                        && !func.r#async(self.ast)
                    {
                        match &self.semantic {
                            SemanticData::Fast(_) => {
                                self.known_functions.insert(None, name, proto_id);
                            }
                            SemanticData::Full { semantic, .. } => {
                                if let Some(sym_id) = semantic.symbol_of(id.node_id().into_raw()) {
                                    // A linked symbol (such as an Annex B block-level function
                                    // that updates this binding) can also reassign it.
                                    let never_reassigned = semantic.linked_symbols(sym_id).count()
                                        == 1
                                        && semantic
                                            .uses(sym_id)
                                            .iter()
                                            .all(|&r| !semantic.reference(r).flags.is_write());
                                    if never_reassigned {
                                        self.known_functions.insert(Some(sym_id), name, proto_id);
                                    }
                                }
                            }
                        }
                    }
                    hoisted_fns.push((func, proto_id, name, None));
                } else if self.is_fast() {
                    return Err(CompileFailure::Bail);
                } else if let Some(default_name) = default_export_name {
                    // An anonymous `export default function` is hoisted like a declaration
                    // and binds the local name `*default*`.
                    let proto_id = self.reserve_proto();
                    hoisted_fns.push((func, proto_id, "*default*", Some(default_name)));
                }
            }
        }
        if let SemanticData::Fast(fast) = &mut self.semantic {
            fast.has_non_top_fns = self.fn_scope_count > hoisted_fns.len();
        }

        // In ES Modules, Phase 1 (`functions[0]`, `<module_init>`) wires static imports and
        // re-exports, pre-declares all top-level bindings in upvalue cells, and instantiates +
        // exports hoisted functions before returning a `<module_body>` closure for Phase 2.
        if self.is_module {
            for id in body_stmts.iter() {
                let stmt = self.ast.get_node_in_sub_range(id);
                match self.ast.stmt_data(stmt) {
                    StmtData::ImportDeclaration(imp) => {
                        self.compile_import_decl(imp)?;
                    }
                    StmtData::ExportNamedDeclaration(exp) if exp.source(self.ast).is_some() => {
                        self.compile_export_named(exp)?;
                    }
                    StmtData::ExportAllDeclaration(exp) => {
                        self.compile_export_all(exp)?;
                    }
                    _ => {}
                }
            }
            self.predeclare_module_bindings(body_stmts);
        }

        // GlobalDeclarationInstantiation (or EvalDeclarationInstantiation): check the
        // declarations against the existing global bindings and create their bindings,
        // including the `var` binding of each eligible block-level function (Annex B.3.2.2).
        if !self.is_module && !self.local_var_env {
            let fn_names: SmallVec<[&'a str; 16]> =
                hoisted_fns.iter().map(|&(_, _, name, _)| name).collect();
            let decls = self.global_declarations(body_stmts, &fn_names);
            if self.eval_in_function {
                self.declare_eval_function_vars(&decls);
            } else if !decls.is_empty() {
                let decls = self.intern_cow(Cow::Owned(decls.encode()));
                self.cur_mut().emit(Instr::DeclareGlobals { decls });
            }
        }
        if self.local_var_env {
            // EvalDeclarationInstantiation with a variable environment of the eval code.
            self.hoist_var_declarations(body_stmts);
            for &(_, _, name, _) in &hoisted_fns {
                self.cur_mut().declare_local(Cow::Borrowed(name), true);
            }
        }
        // Bind the lexical names of eval code before compiling the functions that can
        // reference them, as a function body does.
        if self.eval_top_scope {
            self.predeclare_tdz_stmts(body_stmts, false);
        }
        let mut lexical_stmts = body_stmts.iter();
        let mut bind_lexical_names_before = |this: &mut Self, func: Function<B>| {
            if !this.eval_top_scope {
                return;
            }
            for id in lexical_stmts.by_ref() {
                let stmt = this.ast.get_node_in_sub_range(id);
                let is_func = this.block_function_decl(stmt).is_some_and(|(_, id)| {
                    func.id(this.ast)
                        .is_some_and(|func_id| func_id.node_id() == id.node_id())
                });
                if is_func {
                    break;
                }
                this.predeclare_lexical_stmt(stmt);
            }
        };

        // Compile hoisted top-level functions and bind them to globals (script), module
        // locals, or eval code locals.
        for (func, proto_id, name, inferred_name) in hoisted_fns {
            bind_lexical_names_before(self, func);
            self.compile_function_into(
                func,
                Some(proto_id),
                false,
                inferred_name.map(Cow::Borrowed),
            )?;
            let tmp = self.cur_mut().alloc_reg();
            self.cur_mut()
                .emit(Instr::MakeClosure { dst: tmp, proto_id });
            if self.is_module {
                let storage = self.cur_mut().declare_local(Cow::Borrowed(name), true);
                self.emit_store_storage(storage, tmp);
                self.emit_live_export_sync(name, tmp);
            } else if self.local_var_env {
                let storage = self
                    .cur()
                    .lookup_local(name)
                    .expect("eval code function binding must be declared");
                self.emit_store_storage(storage, tmp);
            } else if self.eval_in_function {
                self.emit_store_var(name, tmp)?;
            } else {
                let name_str = self.intern_str(name);
                self.cur_mut().emit(Instr::SetGlobal {
                    name: name_str,
                    src: tmp,
                });
            }
            self.cur_mut().next_reg = tmp;
        }

        if self.is_module {
            let eval_proto_id = self.reserve_proto();
            let body_name = self.intern_str("<module_body>");
            let body_builder = self.push_builder(body_name, 0, false, false, true);
            body_builder.scope_depth = 1;
            let body_comp = body_builder.alloc_reg();
            body_builder.emit(Instr::LoadUndef { dst: body_comp });
            body_builder.completion_reg = Some(body_comp);

            for id in body_stmts.iter() {
                let stmt = self.ast.get_node_in_sub_range(id);
                match self.ast.stmt_data(stmt) {
                    StmtData::ImportDeclaration(_) | StmtData::ExportAllDeclaration(_) => continue,
                    StmtData::Declaration(decl)
                        if matches!(self.ast.decl_data(decl), DeclData::Function(_)) =>
                    {
                        continue;
                    }
                    StmtData::ExportNamedDeclaration(exp)
                        if exp.source(self.ast).is_some()
                            || exp.declaration(self.ast).is_none()
                            || exp.declaration(self.ast).is_some_and(|d| {
                                matches!(self.ast.decl_data(d), DeclData::Function(_))
                            }) =>
                    {
                        continue;
                    }
                    StmtData::ExportDefaultDeclaration(exp)
                        if matches!(
                            self.ast
                                .export_default_declaration_kind_data(exp.declaration(self.ast)),
                            ExportDefaultDeclarationKindData::Function(_)
                        ) =>
                    {
                        continue;
                    }
                    _ => {}
                }
                self.compile_stmt(stmt)?;
            }

            self.emit_using_scope_exit(1);
            // A module body returns `undefined`, not its completion value: the body runs as
            // an async function when the module has a top-level `await`, and its promise
            // would assimilate a thenable completion value.
            let body_ret = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::LoadUndef { dst: body_ret });
            self.cur_mut().emit(Instr::Return { val: body_ret });
            let body_proto = self.pop_builder();
            if body_proto.code.iter().any(|instr| {
                matches!(
                    instr,
                    Instr::Await { .. } | Instr::Dispose { is_async: true, .. }
                )
            }) {
                self.cold_mut().module_record.has_top_level_await = true;
            }
            self.functions[eval_proto_id as usize] = body_proto;

            let eval_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::MakeClosure {
                dst: eval_reg,
                proto_id: eval_proto_id,
            });
            self.cur_mut().emit(Instr::Return { val: eval_reg });
            let init_proto = self.pop_builder();
            self.functions[0] = init_proto;
            return Ok(());
        }

        // Compile remaining top-level statements (scripts).
        for id in body_stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            match self.ast.stmt_data(stmt) {
                StmtData::Declaration(decl)
                    if matches!(self.ast.decl_data(decl), DeclData::Function(_)) =>
                {
                    continue;
                }
                _ => {}
            }
            self.compile_stmt(stmt)?;
        }

        self.emit_using_scope_exit(0);
        let ret_reg = self.cur().completion_reg.unwrap();
        self.cur_mut().emit(Instr::Return { val: ret_reg });
        let main_proto = self.pop_builder();
        self.functions[0] = main_proto;
        Ok(())
    }

    /// Resolves `name` across the function builder stack, creating upvalue
    /// forwarding links if found in an outer function.
    /// Resolves the reference to `name` from the current function. On the fast path, records
    /// a reference that does not resolve to a binding of the current function, see
    /// [`FunctionBuilder::declare_local_fast`].
    fn resolve_variable(&mut self, name: &'a str) -> Option<VarStorage> {
        let storage = self.resolve_variable_untracked(name);
        if self.is_fast() && matches!(storage, None | Some(VarStorage::Upvalue(_))) {
            self.cur_mut().note_fast_ref(name);
        }
        storage
    }

    fn resolve_variable_untracked(&mut self, name: &str) -> Option<VarStorage> {
        let fn_idx = self.fn_stack.len() - 1;
        if let Some(storage) = self.fn_stack[fn_idx].lookup_local(name) {
            return Some(storage);
        }
        // An ordinary function supplies its own arguments object unless a
        // parameter or local already shadowed it. The expression name is outer.
        if fn_idx == 0 || (name == "arguments" && !self.cur().is_arrow) {
            return None;
        }
        let storage = self.resolve_upvalue_at(fn_idx, name).map(|(s, _)| s);
        if storage.is_none() && name == "arguments" && self.is_fast() {
            // The arrow function can use the arguments object of an enclosing function,
            // which only the full path finds.
            self.fast_arrow_arguments = true;
        }
        storage
    }

    fn resolve_variable_at_with_name(
        &mut self,
        fn_idx: usize,
        name: &str,
    ) -> Option<(VarStorage, Cow<'a, str>)> {
        if let Some(binding) = self.fn_stack[fn_idx]
            .locals
            .iter()
            .rev()
            .find(|b| b.name == name)
        {
            return Some((binding.storage, binding.name.clone()));
        }
        if fn_idx == 0 {
            return None;
        }
        self.resolve_upvalue_at(fn_idx, name)
    }

    fn resolve_upvalue_at(
        &mut self,
        fn_idx: usize,
        name: &str,
    ) -> Option<(VarStorage, Cow<'a, str>)> {
        if let Some(uv_idx) = self.fn_stack[fn_idx]
            .upvalue_names
            .iter()
            .position(|n| n.as_ref() == name)
        {
            let uv_name = self.fn_stack[fn_idx].upvalue_names[uv_idx].clone();
            return Some((VarStorage::Upvalue(uv_idx as u16), uv_name));
        }

        let (outer, outer_name) = self.resolve_variable_at_with_name(fn_idx - 1, name)?;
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
        self.fn_stack[fn_idx].upvalue_names.push(outer_name.clone());
        Some((VarStorage::Upvalue(uv_idx), outer_name))
    }

    /// Returns the builder of the derived class constructor whose `this` binding the current
    /// function uses: the current function, or the function that an arrow function is
    /// nested in.
    fn enclosing_derived_ctor(&self) -> Option<&FunctionBuilder<'a, B>> {
        self.fn_stack
            .iter()
            .rev()
            .find(|b| !b.is_arrow)
            .filter(|b| b.derived_ctor)
    }

    /// Emits `dst = this`. In a derived class constructor, and in its arrow functions, this
    /// throws a `ReferenceError` before `super()` binds `this` (ECMA-262 GetThisBinding).
    fn emit_load_this(&mut self, dst: u16) {
        let Some(ctor) = self.enclosing_derived_ctor() else {
            self.cur_mut().emit(Instr::LoadThis { dst });
            return;
        };
        if !self.cur().is_arrow {
            let checked = !ctor.this_initialized;
            self.cur_mut().emit(Instr::LoadThis { dst });
            if checked {
                let name = self.intern_str("this");
                self.cur_mut().emit(Instr::CheckTdz { src: dst, name });
            }
        } else if ctor.derived_ctor_fn_var().is_some() {
            self.emit_load_lexical_var(dst, "<this>");
            let name = self.intern_str("this");
            self.cur_mut().emit(Instr::CheckTdz { src: dst, name });
        } else {
            self.cur_mut().emit(Instr::LoadThis { dst });
        }
    }

    /// Emits a check that `this` is initialized before a super property reference, which
    /// reads `this` first (ECMA-262 MakeSuperPropertyReference).
    fn emit_super_this_check(&mut self) {
        let Some(ctor) = self.enclosing_derived_ctor() else {
            return;
        };
        if (!self.cur().is_arrow && ctor.this_initialized)
            || (self.cur().is_arrow && ctor.derived_ctor_fn_var().is_none())
        {
            return;
        }
        let save = self.cur().next_reg;
        let tmp = self.cur_mut().alloc_reg();
        self.emit_load_this(tmp);
        self.cur_mut().next_reg = save;
    }

    /// Starts the explicit constructor of a derived class in the current builder (see
    /// [`ColdFnStacks::derived_ctor_fn_var`]).
    fn begin_derived_ctor(&mut self, fn_var: Option<String>) {
        let builder = self.cur_mut();
        builder.derived_ctor = true;
        let Some(fn_var) = fn_var else {
            return;
        };
        builder.cold_mut().derived_ctor_fn_var = Some(fn_var);
        let tmp = self.cur_mut().alloc_reg();
        // `Instr::SuperCallFrom` stores `this` in local cell 0 of the constructor frame.
        let this_cell = self.cur_mut().declare_local(Cow::Borrowed("<this>"), true);
        debug_assert!(matches!(this_cell, VarStorage::LocalCell(0)));
        self.cur_mut().emit(Instr::LoadEmpty { dst: tmp });
        self.emit_store_storage(this_cell, tmp);
        let new_target_cell = self
            .cur_mut()
            .declare_local(Cow::Borrowed("<new.target>"), true);
        self.cur_mut().emit(Instr::LoadNewTarget { dst: tmp });
        self.emit_store_storage(new_target_cell, tmp);
        self.cur_mut().next_reg = tmp;
    }

    /// In an arrow function of a constructor that keeps `this` in its `<this>` binding,
    /// captures that binding as upvalue 0 of the arrow function. Such an arrow function
    /// can be created before `super()`, and the VM reads the receiver of a super property
    /// from that upvalue while the `this` that the arrow function captured is uninitialized.
    fn capture_derived_ctor_this(&mut self) {
        if self.cur().is_arrow
            && self
                .enclosing_derived_ctor()
                .is_some_and(|b| b.derived_ctor_fn_var().is_some())
        {
            debug_assert!(self.cur().upvalues.is_empty());
            let _ = self.resolve_variable("<this>");
        }
    }

    /// Returns whether `stmt` is the expression statement `super(...)`.
    fn is_super_call_stmt(&self, stmt: Stmt<B>) -> bool {
        let StmtData::ExpressionStatement(es) = self.ast.stmt_data(stmt) else {
            return false;
        };
        matches!(
            self.ast.expr_data(es.expression(self.ast)),
            ExprData::CallExpression(call)
                if matches!(self.ast.expr_data(call.callee(self.ast)), ExprData::Super(_))
        )
    }

    /// Returns the source range of the derived class constructor `ctor` that can run before
    /// `super()` binds `this`: up to the end of its first top-level `super(...)` statement, or
    /// all of it.
    fn unbound_this_span(&self, ctor: Function<B>) -> Span {
        let span = self.ast.span(ctor.node_id());
        let first_super = ctor
            .body(self.ast)
            .body(self.ast)
            .iter()
            .map(|id| self.ast.get_node_in_sub_range(id))
            .find(|&stmt| self.is_super_call_stmt(stmt));
        match first_super {
            Some(stmt) => Span::new(span.start, self.ast.span(stmt.node_id()).end),
            None => span,
        }
    }

    /// Returns whether the source range `span` contains an arrow function.
    fn contains_arrow_function(&self, span: Span) -> bool {
        let SemanticData::Full {
            semantic, raw_ast, ..
        } = &self.semantic
        else {
            return true;
        };
        semantic.iter_scopes().any(|entry| {
            let scope = entry.scope;
            if scope.kind != ScopeKind::Function
                || raw_ast.node_kind(scope.node) != NodeKind::ArrowFunctionExpression
            {
                return false;
            }
            let arrow = raw_ast.span(scope.node);
            span.start <= arrow.start && arrow.end <= span.end
        })
    }

    fn emit_load_lexical_var(&mut self, dst: u16, name: &str) {
        let storage = self
            .resolve_variable_untracked(name)
            .expect("synthetic lexical variable must exist");
        match storage {
            VarStorage::LocalReg(r) => {
                if dst != r {
                    self.cur_mut().emit(Instr::Move { dst, src: r });
                }
            }
            VarStorage::LocalCell(slot) => {
                self.cur_mut().emit(Instr::GetLocalCell { dst, slot });
            }
            VarStorage::Upvalue(idx) => {
                self.cur_mut().emit(Instr::GetUpval { dst, idx });
            }
        }
    }

    /// Returns the `with` scopes, innermost first, whose object environments are between the
    /// current position and the binding that `name` refers to, as `(function index, index in
    /// with_scopes)` pairs. A reference to `name` looks up these binding objects first.
    fn with_object_scopes(&self, name: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        if self.active_withs == 0 {
            return out;
        }
        for (fn_idx, fb) in self.fn_stack.iter().enumerate().rev() {
            // An ordinary function binds `arguments` in its function scope.
            let binding_depth = fb
                .lookup_local_with_depth(name)
                .map(|(_, d)| d)
                .or_else(|| (name == "arguments" && !fb.is_arrow && !fb.is_top_level).then_some(0));
            if let Some(cold) = fb.cold() {
                // A parameter of a function with parameter expressions is not in the
                // environment of the body, so the variable object of eval code hides it.
                let param_binding = cold
                    .param_env_locals
                    .zip(fb.locals.iter().rposition(|l| l.name == name))
                    .is_some_and(|(count, idx)| idx < count)
                    || (fn_idx == 0
                        && binding_depth.is_some_and(|d| d <= self.eval_level_base)
                        && cold.param_env_names.iter().any(|n| n == name));
                for (with_idx, scope) in cold.with_scopes.iter().enumerate().rev() {
                    // The variable object of eval code in the parameter list of a function
                    // with parameter expressions is outside the environment of the
                    // parameters, so only the one of the body hides them.
                    let hides_param = param_binding
                        && scope.implicit
                        && !cold.with_scopes[with_idx + 1..]
                            .iter()
                            .any(|s| s.implicit && s.depth == scope.depth);
                    if binding_depth.is_some_and(|d| scope.depth <= d) && !hides_param {
                        break;
                    }
                    out.push((fn_idx, with_idx));
                }
            }
            if binding_depth.is_some() {
                break;
            }
        }
        out
    }

    /// Whether a `with` object environment can supply the binding of a reference to `name`
    /// at the current position.
    fn with_applies(&self, name: &str) -> bool {
        self.active_withs != 0 && !self.with_object_scopes(name).is_empty()
    }

    /// Resolves a reference to `name` through the object environments of the enclosing
    /// `with` statements (ECMA-262 ResolveBinding). When one can supply the binding, returns
    /// a new register that holds the binding object that has the binding, or `undefined`
    /// when the reference resolves to a declarative or global binding.
    fn emit_resolve_with(&mut self, name: &'a str) -> Option<u16> {
        if !self.with_applies(name) {
            return None;
        }
        let base = self.cur_mut().alloc_reg();
        self.emit_resolve_with_into(name, base);
        Some(base)
    }

    /// Like [`Self::emit_resolve_with`], but writes the binding object or `undefined` to
    /// `base`. Returns `false` and emits nothing when no `with` object can supply the binding.
    fn emit_resolve_with_into(&mut self, name: &'a str, base: u16) -> bool {
        let scopes = self.with_object_scopes(name);
        if scopes.is_empty() {
            return false;
        }
        let save = self.cur().next_reg;
        let count = scopes.len() as u16;
        let objs = self.cur_mut().alloc_regs(count);
        for (i, (fn_idx, with_idx)) in scopes.into_iter().enumerate() {
            let binding = self.fn_stack[fn_idx].cold().unwrap().with_scopes[with_idx]
                .binding
                .clone();
            self.emit_load_lexical_var(objs + i as u16, &binding);
        }
        let name_id = self.intern_str(name);
        self.cur_mut().emit(Instr::ResolveWith {
            dst: base,
            name: name_id,
            objs,
            count,
        });
        self.cur_mut().next_reg = save;
        true
    }

    /// Evaluates the callee of a call when it is an identifier reference that a `with` object
    /// can supply: writes the function to `callee_reg` and the this value of the call, the
    /// binding object or `undefined` (ECMA-262 EvaluateCall step 1.b), to `this_reg`. Returns
    /// `false` and emits nothing otherwise.
    fn compile_with_callee(&mut self, callee: Expr<B>, callee_reg: u16, this_reg: u16) -> bool {
        let ExprData::IdentifierReference(ident) = self.ast.expr_data(callee) else {
            return false;
        };
        let name = self.ast.get_utf8(ident.name(self.ast));
        if !self.with_applies(name) {
            return false;
        }
        // The variable object of a function is not a `with` object: its functions get an
        // `undefined` this value.
        let scopes = self.with_object_scopes(name);
        let var_objects: Vec<String> = scopes
            .iter()
            .map(|&(fn_idx, with_idx)| &self.fn_stack[fn_idx].cold().unwrap().with_scopes[with_idx])
            .filter(|scope| scope.implicit)
            .map(|scope| scope.binding.clone())
            .collect();
        let only_var_objects = var_objects.len() == scopes.len();
        self.emit_param_tdz_throw(ident.node_id().into_raw(), name);
        self.emit_resolve_with_into(name, this_reg);
        self.emit_load_resolved_var(this_reg, callee_reg, name);
        if only_var_objects {
            self.cur_mut().emit(Instr::LoadUndef { dst: this_reg });
        } else {
            // Both kinds of object can supply the binding: the this value depends on the
            // object that the name resolved to.
            let save = self.cur().next_reg;
            let obj = self.cur_mut().alloc_reg();
            let same = self.cur_mut().alloc_reg();
            for binding in var_objects {
                self.emit_load_lexical_var(obj, &binding);
                self.cur_mut().emit(Instr::StrictEq {
                    dst: same,
                    lhs: this_reg,
                    rhs: obj,
                });
                let skip = self.cur_mut().emit(Instr::JumpIfFalse {
                    cond: same,
                    target: 0,
                });
                self.cur_mut().emit(Instr::LoadUndef { dst: this_reg });
                let end = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, end);
            }
            self.cur_mut().next_reg = save;
        }
        if self.needs_tdz_check(ident.node_id().into_raw()) {
            self.emit_check_tdz(callee_reg, name);
        }
        true
    }

    /// Emits code that runs `with_obj` when the register `base` from
    /// [`Self::emit_resolve_with`] holds a binding object, and `lexical` otherwise.
    fn emit_with_branch(
        &mut self,
        base: u16,
        with_obj: impl FnOnce(&mut Self) -> CompileResult,
        lexical: impl FnOnce(&mut Self) -> CompileResult,
    ) -> CompileResult {
        let to_lexical = self.cur_mut().emit(Instr::JumpIfNullish {
            val: base,
            target: 0,
        });
        with_obj(self)?;
        let to_end = self.cur_mut().emit(Instr::Jump { target: 0 });
        let lexical_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(to_lexical, lexical_pc);
        lexical(self)?;
        let end = self.cur().current_pc();
        self.cur_mut().patch_jump(to_end, end);
        Ok(())
    }

    /// Loads the value of the reference to `name` that [`Self::emit_resolve_with`] resolved
    /// to the base in `base` (ECMA-262 GetValue).
    fn emit_load_resolved_var(&mut self, base: u16, dst: u16, name: &'a str) {
        let name_id = self.intern_str(name);
        let to_lexical = self.cur_mut().emit(Instr::JumpIfNullish {
            val: base,
            target: 0,
        });
        self.cur_mut().emit(Instr::GetWithBinding {
            dst,
            obj: base,
            name: name_id,
        });
        let to_end = self.cur_mut().emit(Instr::Jump { target: 0 });
        let lexical_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(to_lexical, lexical_pc);
        self.emit_load_declarative_var(dst, name);
        let end = self.cur().current_pc();
        self.cur_mut().patch_jump(to_end, end);
    }

    /// Stores `src` to the reference to `name` that [`Self::emit_resolve_with`] resolved to
    /// the base in `base` (ECMA-262 PutValue).
    fn emit_store_resolved_var(&mut self, base: u16, name: &'a str, src: u16) -> CompileResult {
        let name_id = self.intern_str(name);
        self.emit_with_branch(
            base,
            |c| {
                c.cur_mut().emit(Instr::SetWithBinding {
                    obj: base,
                    name: name_id,
                    src,
                });
                Ok(())
            },
            |c| c.emit_store_var_lexical(name, src),
        )
    }

    fn emit_load_var(&mut self, dst: u16, name: &'a str) {
        let save = self.cur().next_reg;
        if let Some(base) = self.emit_resolve_with(name) {
            self.emit_load_resolved_var(base, dst, name);
            self.cur_mut().next_reg = save;
            return;
        }
        self.emit_load_declarative_var(dst, name);
    }

    /// Loads the value of `name` from its declarative or global binding, ignoring the object
    /// environments of `with` statements.
    fn emit_load_declarative_var(&mut self, dst: u16, name: &'a str) {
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
                if name == "arguments" && !self.cur().is_arrow && !self.cur().is_top_level {
                    self.cur_mut().uses_arguments = true;
                    self.cur_mut().emit(Instr::LoadArguments { dst });
                    return;
                }
                if let Some((ns_var, exp_name)) = self.get_imported_binding(name) {
                    self.emit_load_lexical_var(dst, &ns_var);
                    let key = self.intern_cow(exp_name);
                    let ic = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::GetProp {
                        dst,
                        obj: dst,
                        key,
                        ic,
                    });
                } else {
                    let name_id = self.intern_str(name);
                    self.cur_mut().emit(Instr::GetGlobal { dst, name: name_id });
                }
            }
        }
    }

    fn emit_store_var(&mut self, name: &'a str, src: u16) -> CompileResult {
        let save = self.cur().next_reg;
        if let Some(base) = self.emit_resolve_with(name) {
            self.emit_store_resolved_var(base, name, src)?;
            self.cur_mut().next_reg = save;
            return Ok(());
        }
        self.emit_store_var_lexical(name, src)
    }

    /// Evaluates `delete name` for a reference to `name` that resolves to a declarative or
    /// global binding.
    fn emit_delete_declarative_var(&mut self, dst: u16, name: &'a str) {
        if self.resolve_variable(name).is_some()
            || self.has_imported_binding(name)
            || (name == "arguments" && !self.cur().is_arrow && !self.cur().is_top_level)
        {
            // A declarative binding cannot be deleted.
            self.cur_mut().emit(Instr::LoadFalse { dst });
        } else {
            let name = self.intern_str(name);
            self.cur_mut().emit(Instr::DeleteGlobal { dst, name });
        }
    }

    /// Returns `true` if resolving `name` from the current scope refers directly
    /// to a module top-level binding (at `fn_stack[0]`, `scope_depth == 1`).
    fn resolves_to_module_top_binding(&self, name: &str) -> bool {
        if !self.is_module {
            return false;
        }
        for (idx, fb) in self.fn_stack.iter().enumerate().rev() {
            if let Some(binding) = fb.locals.iter().rev().find(|b| b.name == name) {
                return idx == 0 && binding.scope_depth == 1;
            }
        }
        false
    }

    fn emit_store_var_lexical(&mut self, name: &'a str, src: u16) -> CompileResult {
        let fn_idx = self.fn_stack.len() - 1;
        if let Some((storage, scope_depth, kind)) = self.fn_stack[fn_idx].lookup_local_full(name) {
            if kind == BindingKind::FunctionName && !self.cur().strict && self.class_depth == 0 {
                // The eval code of a function expression assigns to the name of the function.
                return Ok(());
            }
            if kind != BindingKind::Mutable {
                let msg = self.intern_str("Assignment to constant variable.");
                self.cur_mut().emit(Instr::ThrowTypeError { msg });
                return Ok(());
            }
            let sync_export = (self.is_module && fn_idx == 0 && scope_depth == 1)
                || self.is_eval_exported_binding(fn_idx, name, scope_depth);
            self.emit_store_storage(storage, src);
            if sync_export {
                self.emit_live_export_sync(name, src);
            }
            return Ok(());
        }

        if self.is_fast() {
            self.cur_mut().note_fast_ref(name);
        }
        let mut outer_match = None;
        for (idx, fb) in self.fn_stack[..fn_idx].iter().enumerate().rev() {
            if let Some((_, scope_depth, kind)) = fb.lookup_local_full(name) {
                outer_match = Some((idx, scope_depth, kind));
                break;
            }
        }

        if let Some((idx, scope_depth, kind)) = outer_match {
            if kind == BindingKind::FunctionName && !self.cur().strict && self.class_depth == 0 {
                return Ok(());
            }
            if kind != BindingKind::Mutable {
                let msg = self.intern_str("Assignment to constant variable.");
                self.cur_mut().emit(Instr::ThrowTypeError { msg });
                return Ok(());
            }
            let sync_export = (self.is_module && idx == 0 && scope_depth == 1)
                || self.is_eval_exported_binding(idx, name, scope_depth);
            let (storage, _) = self
                .resolve_upvalue_at(fn_idx, name)
                .expect("outer local must resolve to upvalue");
            self.emit_store_storage(storage, src);
            if sync_export {
                self.emit_live_export_sync(name, src);
            }
            return Ok(());
        }

        if (!self.const_globals.is_empty() && self.const_globals.contains(name))
            || self.has_imported_binding(name)
        {
            let msg = self.intern_str("Assignment to constant variable.");
            self.cur_mut().emit(Instr::ThrowTypeError { msg });
            return Ok(());
        }

        if self.is_fast()
            && !self.known_functions.is_empty()
            && self.known_functions.get_by_name(name).is_some()
        {
            return Err(CompileFailure::Bail);
        }

        if self.is_fast() && name == "arguments" && fn_idx > 0 {
            // An assignment to the arguments binding of a function needs the full path,
            // which keeps the binding in a local.
            return Err(CompileFailure::Bail);
        }

        let name_id = self.intern_str(name);
        self.cur_mut().emit(Instr::SetGlobal { name: name_id, src });
        Ok(())
    }

    /// Whether the binding `name` of the function `fn_idx` at the scope depth `scope_depth` is
    /// a binding around the direct eval call of this eval code that a module exports.
    fn is_eval_exported_binding(&self, fn_idx: usize, name: &str, scope_depth: u32) -> bool {
        fn_idx == 0 && scope_depth <= self.eval_level_base && self.eval_exports.contains_key(name)
    }

    fn emit_live_export_sync(&mut self, local_name: &str, val_reg: u16) {
        if let Some(exp_names) = self.eval_exports.get(local_name).cloned() {
            // Eval code in a module assigns to a binding that the module exports.
            for exp_name in exp_names {
                let id = self.intern_cow(Cow::Owned(exp_name));
                self.cur_mut().emit(Instr::ExportBinding {
                    name: id,
                    val: val_reg,
                });
            }
            return;
        }
        let Some(cold) = self.cold.as_deref() else {
            return;
        };
        if cold.exported_locals.is_empty() {
            return;
        }
        if let Some(exp_names) = cold.exported_locals.get(local_name).cloned() {
            for exp_name in exp_names {
                let id = self.intern_cow(exp_name);
                self.cur_mut().emit(Instr::ExportBinding {
                    name: id,
                    val: val_reg,
                });
            }
        }
    }

    fn module_export_name_str(&self, name: ModuleExportName<B>) -> Cow<'a, str> {
        match self.ast.module_export_name_data(name) {
            ModuleExportNameData::IdentifierName(id) => {
                Cow::Borrowed(self.ast.get_utf8(id.name(self.ast)))
            }
            ModuleExportNameData::StringLiteral(sl) => {
                self.ast.get_wtf8(sl.value(self.ast)).to_string_lossy()
            }
        }
    }

    fn has_json_import_attr(&self, attrs: SubRange<ImportAttribute<B>>) -> bool {
        for id in attrs.iter() {
            let attr = self.ast.get_node_in_sub_range(id);
            let k = self.module_export_name_str(attr.key(self.ast));
            let v = self
                .ast
                .get_wtf8(attr.value(self.ast).value(self.ast))
                .to_string_lossy();
            if k == "type" && v == "json" {
                return true;
            }
        }
        false
    }

    fn predeclare_module_bindings(&mut self, stmts: SubRange<Stmt<B>>) {
        // `var` declarations of `export var`, which `collect_hoisted_vars` does not visit.
        let mut exported_vars = Vec::new();
        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            let decl_opt = match self.ast.stmt_data(stmt) {
                StmtData::Declaration(d) => Some(d),
                StmtData::ExportNamedDeclaration(exp) => exp.declaration(self.ast),
                StmtData::ExportDefaultDeclaration(exp) => {
                    match self
                        .ast
                        .export_default_declaration_kind_data(exp.declaration(self.ast))
                    {
                        ExportDefaultDeclarationKindData::Function(f) => {
                            if let Some(id) = f.id(self.ast) {
                                let name = self.ast.get_utf8(id.name(self.ast));
                                self.cur_mut().declare_local(Cow::Borrowed(name), true);
                            }
                            None
                        }
                        ExportDefaultDeclarationKindData::Class(c) => {
                            if let Some(id) = c.id(self.ast) {
                                let name = self.ast.get_utf8(id.name(self.ast));
                                self.cur_mut().declare_local(Cow::Borrowed(name), true);
                                let init_end = self.ast.span(stmt.node_id()).end;
                                self.predeclare_tdz_class(c, false, false, init_end, false);
                            }
                            None
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some(decl) = decl_opt {
                let init_end = self.ast.span(stmt.node_id()).end;
                match self.ast.decl_data(decl) {
                    DeclData::VariableDeclaration(vd) => {
                        let is_const = matches!(
                            vd.kind(self.ast),
                            VariableKind::Const | VariableKind::Using | VariableKind::AwaitUsing
                        );
                        let is_exported_var = vd.kind(self.ast) == VariableKind::Var
                            && matches!(
                                self.ast.stmt_data(stmt),
                                StmtData::ExportNamedDeclaration(_)
                            );
                        for id in vd.declarators(self.ast).iter() {
                            let d = self.ast.get_node_in_sub_range(id);
                            let mut names = Vec::new();
                            self.collect_pat_idents(d.id(self.ast), &mut names);
                            for HoistedVar { name, .. } in names {
                                self.cur_mut().declare_local_with_const(
                                    Cow::Borrowed(name),
                                    true,
                                    is_const,
                                );
                                if is_exported_var {
                                    exported_vars.push(name);
                                }
                            }
                        }
                    }
                    DeclData::Function(f) => {
                        if let Some(id) = f.id(self.ast) {
                            let name = self.ast.get_utf8(id.name(self.ast));
                            self.cur_mut().declare_local(Cow::Borrowed(name), true);
                        }
                    }
                    DeclData::Class(c) => {
                        if let Some(id) = c.id(self.ast) {
                            let name = self.ast.get_utf8(id.name(self.ast));
                            self.cur_mut().declare_local(Cow::Borrowed(name), true);
                        }
                    }
                    _ => {}
                }
                self.predeclare_tdz_decl(decl, init_end, false);
            }
        }
        // A `var` binding is initialized to `undefined` when the module is instantiated.
        if !exported_vars.is_empty() {
            let save = self.cur().next_reg;
            let reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::LoadUndef { dst: reg });
            for name in exported_vars {
                self.emit_live_export_sync(name, reg);
            }
            self.cur_mut().next_reg = save;
        }
        if self.has_any_var {
            let mut hoisted_vars = Vec::new();
            self.collect_hoisted_vars(stmts, &mut hoisted_vars);
            let save = self.cur().next_reg;
            let mut undef_reg = None;
            for HoistedVar { name, .. } in hoisted_vars {
                self.cur_mut().declare_local(Cow::Borrowed(name), true);
                if self.is_exported_local(name) {
                    let reg = *undef_reg.get_or_insert_with(|| {
                        let r = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::LoadUndef { dst: r });
                        r
                    });
                    self.emit_live_export_sync(name, reg);
                }
            }
            self.cur_mut().next_reg = save;
        }
    }

    fn prescan_module_exports(&mut self, stmts: SubRange<Stmt<B>>) {
        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            if let StmtData::ExportDefaultDeclaration(exp) = self.ast.stmt_data(stmt) {
                // The local binding of a default function or named class declaration updates
                // the default export when it changes.
                let local = match self
                    .ast
                    .export_default_declaration_kind_data(exp.declaration(self.ast))
                {
                    ExportDefaultDeclarationKindData::Function(f) => Some(
                        f.id(self.ast)
                            .map_or("*default*", |id| self.ast.get_utf8(id.name(self.ast))),
                    ),
                    ExportDefaultDeclarationKindData::Class(c) => c
                        .id(self.ast)
                        .map(|id| self.ast.get_utf8(id.name(self.ast))),
                    _ => None,
                };
                if let Some(local) = local {
                    self.cold_mut()
                        .exported_locals
                        .entry(Cow::Borrowed(local))
                        .or_default()
                        .push(Cow::Borrowed("default"));
                }
            }
            if let StmtData::ExportNamedDeclaration(exp) = self.ast.stmt_data(stmt) {
                if let Some(decl) = exp.declaration(self.ast) {
                    match self.ast.decl_data(decl) {
                        DeclData::VariableDeclaration(vd) => {
                            for id in vd.declarators(self.ast).iter() {
                                let d = self.ast.get_node_in_sub_range(id);
                                let mut names = Vec::new();
                                self.collect_pat_idents(d.id(self.ast), &mut names);
                                for HoistedVar { name: n, .. } in names {
                                    self.cold_mut()
                                        .exported_locals
                                        .entry(Cow::Borrowed(n))
                                        .or_default()
                                        .push(Cow::Borrowed(n));
                                }
                            }
                        }
                        DeclData::Function(f) => {
                            if let Some(id) = f.id(self.ast) {
                                let n = self.ast.get_utf8(id.name(self.ast));
                                self.cold_mut()
                                    .exported_locals
                                    .entry(Cow::Borrowed(n))
                                    .or_default()
                                    .push(Cow::Borrowed(n));
                            }
                        }
                        DeclData::Class(c) => {
                            if let Some(id) = c.id(self.ast) {
                                let n = self.ast.get_utf8(id.name(self.ast));
                                self.cold_mut()
                                    .exported_locals
                                    .entry(Cow::Borrowed(n))
                                    .or_default()
                                    .push(Cow::Borrowed(n));
                            }
                        }
                        _ => {}
                    }
                } else if exp.source(self.ast).is_none() {
                    for id in exp.specifiers(self.ast).iter() {
                        let sp = self.ast.get_node_in_sub_range(id);
                        let local = self.module_export_name_str(sp.local(self.ast));
                        let exported = self.module_export_name_str(sp.exported(self.ast));
                        self.cold_mut()
                            .exported_locals
                            .entry(local)
                            .or_default()
                            .push(exported);
                    }
                }
            }
        }
    }

    /// Records the import and export entries of the module (ECMA-262 ParseModule steps 4-10),
    /// so that the runtime can resolve them when it links the module graph.
    fn collect_module_record(&mut self, stmts: SubRange<Stmt<B>>) {
        // Imported local name -> (module request, import name).
        let mut imports: FxHashMap<&'a str, (u32, u32)> = FxHashMap::default();
        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            let StmtData::ImportDeclaration(imp) = self.ast.stmt_data(stmt) else {
                continue;
            };
            let spec = self
                .ast
                .get_wtf8(imp.source(self.ast).value(self.ast))
                .to_string_lossy();
            let request = self.intern_cow(spec);
            // A source phase import binds the module source, not an export.
            let is_source_phase = imp.phase(self.ast) == Some(ImportPhase::Source);
            // A defer phase import binds the deferred namespace object of the module.
            let namespace_name = if imp.phase(self.ast) == Some(ImportPhase::Defer) {
                MODULE_NAME_DEFERRED
            } else {
                MODULE_NAME_ALL
            };
            for id in imp.specifiers(self.ast).iter() {
                let sp = self.ast.get_node_in_sub_range(id);
                let (local, import_name) = match self.ast.import_declaration_specifier_data(sp) {
                    ImportDeclarationSpecifierData::ImportSpecifier(is) => {
                        let imported = self.module_export_name_str(is.imported(self.ast));
                        let local = self.ast.get_utf8(is.local(self.ast).name(self.ast));
                        (local, self.intern_cow(imported))
                    }
                    ImportDeclarationSpecifierData::ImportDefaultSpecifier(ids) => {
                        let local = self.ast.get_utf8(ids.local(self.ast).name(self.ast));
                        (local, self.intern_str("default"))
                    }
                    ImportDeclarationSpecifierData::ImportNamespaceSpecifier(ins) => {
                        let local = self.ast.get_utf8(ins.local(self.ast).name(self.ast));
                        (local, namespace_name)
                    }
                };
                if is_source_phase {
                    continue;
                }
                self.cold_mut()
                    .module_record
                    .imports
                    .push(ModuleImportEntry {
                        request,
                        import_name,
                    });
                imports.insert(local, (request, import_name));
            }
        }

        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            match self.ast.stmt_data(stmt) {
                StmtData::ExportNamedDeclaration(exp) => {
                    if let Some(decl) = exp.declaration(self.ast) {
                        let mut names = Vec::new();
                        match self.ast.decl_data(decl) {
                            DeclData::VariableDeclaration(vd) => {
                                for id in vd.declarators(self.ast).iter() {
                                    let d = self.ast.get_node_in_sub_range(id);
                                    let mut idents = Vec::new();
                                    self.collect_pat_idents(d.id(self.ast), &mut idents);
                                    names.extend(idents.into_iter().map(|v| v.name));
                                }
                            }
                            DeclData::Function(f) => {
                                names.extend(
                                    f.id(self.ast)
                                        .map(|id| self.ast.get_utf8(id.name(self.ast))),
                                );
                            }
                            DeclData::Class(c) => {
                                names.extend(
                                    c.id(self.ast)
                                        .map(|id| self.ast.get_utf8(id.name(self.ast))),
                                );
                            }
                            _ => {}
                        }
                        for name in names {
                            let name = self.intern_str(name);
                            self.cold_mut()
                                .module_record
                                .local_exports
                                .push(ModuleLocalExport {
                                    export_name: name,
                                    local_name: name,
                                });
                        }
                    } else if let Some(src_lit) = exp.source(self.ast) {
                        let spec = self.ast.get_wtf8(src_lit.value(self.ast)).to_string_lossy();
                        let request = self.intern_cow(spec);
                        for id in exp.specifiers(self.ast).iter() {
                            let sp = self.ast.get_node_in_sub_range(id);
                            let import_name = self.module_export_name_str(sp.local(self.ast));
                            let export_name = self.module_export_name_str(sp.exported(self.ast));
                            let import_name = self.intern_cow(import_name);
                            let export_name = self.intern_cow(export_name);
                            self.cold_mut().module_record.indirect_exports.push(
                                ModuleIndirectExport {
                                    export_name,
                                    request,
                                    import_name,
                                },
                            );
                        }
                    } else {
                        for id in exp.specifiers(self.ast).iter() {
                            let sp = self.ast.get_node_in_sub_range(id);
                            let local = self.module_export_name_str(sp.local(self.ast));
                            let export_name = self.module_export_name_str(sp.exported(self.ast));
                            let export_name = self.intern_cow(export_name);
                            match imports.get(local.as_ref()) {
                                // A re-export of an imported binding or namespace object
                                // forwards the binding of the imported module.
                                Some(&(request, import_name)) => {
                                    self.cold_mut().module_record.indirect_exports.push(
                                        ModuleIndirectExport {
                                            export_name,
                                            request,
                                            import_name,
                                        },
                                    );
                                }
                                _ => {
                                    let local_name = self.intern_cow(local);
                                    self.cold_mut().module_record.local_exports.push(
                                        ModuleLocalExport {
                                            export_name,
                                            local_name,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                StmtData::ExportDefaultDeclaration(exp) => {
                    let local = match self
                        .ast
                        .export_default_declaration_kind_data(exp.declaration(self.ast))
                    {
                        ExportDefaultDeclarationKindData::Function(f) => f
                            .id(self.ast)
                            .map(|id| self.ast.get_utf8(id.name(self.ast))),
                        ExportDefaultDeclarationKindData::Class(c) => c
                            .id(self.ast)
                            .map(|id| self.ast.get_utf8(id.name(self.ast))),
                        _ => None,
                    };
                    let export_name = self.intern_str("default");
                    let local_name = self.intern_str(local.unwrap_or("*default*"));
                    self.cold_mut()
                        .module_record
                        .local_exports
                        .push(ModuleLocalExport {
                            export_name,
                            local_name,
                        });
                }
                StmtData::ExportAllDeclaration(exp) => {
                    let spec = self
                        .ast
                        .get_wtf8(exp.source(self.ast).value(self.ast))
                        .to_string_lossy();
                    let request = self.intern_cow(spec);
                    if let Some(exported) = exp.exported(self.ast) {
                        let export_name = self.module_export_name_str(exported);
                        let export_name = self.intern_cow(export_name);
                        self.cold_mut()
                            .module_record
                            .indirect_exports
                            .push(ModuleIndirectExport {
                                export_name,
                                request,
                                import_name: MODULE_NAME_ALL,
                            });
                    } else {
                        self.cold_mut().module_record.star_exports.push(request);
                    }
                }
                _ => {}
            }
        }
    }

    fn compile_import_decl(&mut self, imp: ImportDeclaration<B>) -> CompileResult {
        let spec_str = self
            .ast
            .get_wtf8(imp.source(self.ast).value(self.ast))
            .to_string_lossy();
        let is_json = self.has_json_import_attr(imp.attributes(self.ast));
        let is_defer = imp.phase(self.ast) == Some(ImportPhase::Defer);
        let spec_id = self.intern_cow(spec_str);
        self.cold_mut().module_deps.push(ModuleDep {
            spec: spec_id,
            is_json,
            is_defer,
        });
        let save = self.cur().next_reg;
        let ns_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::ImportModule {
            dst: ns_reg,
            spec: spec_id,
            is_json,
            is_defer,
        });

        let specs = imp.specifiers(self.ast);
        if specs.is_empty() {
            self.cur_mut().next_reg = save;
            return Ok(());
        }

        let ns_local_name = format!("__ns_{}", self.next_ns_id);
        self.next_ns_id += 1;
        // Always box namespace local in a cell so nested functions can capture live imports.
        let ns_storage = self
            .cur_mut()
            .declare_local(Cow::Owned(ns_local_name.clone()), true);
        self.emit_store_storage(ns_storage, ns_reg);

        for id in specs.iter() {
            let sp = self.ast.get_node_in_sub_range(id);
            match self.ast.import_declaration_specifier_data(sp) {
                ImportDeclarationSpecifierData::ImportSpecifier(is) => {
                    let imported = self.module_export_name_str(is.imported(self.ast));
                    let local = self.ast.get_utf8(is.local(self.ast).name(self.ast));
                    self.cold_mut()
                        .imported_bindings
                        .insert(local, (ns_local_name.clone(), imported));
                }
                ImportDeclarationSpecifierData::ImportDefaultSpecifier(ids) => {
                    let local = self.ast.get_utf8(ids.local(self.ast).name(self.ast));
                    self.cold_mut()
                        .imported_bindings
                        .insert(local, (ns_local_name.clone(), Cow::Borrowed("default")));
                }
                ImportDeclarationSpecifierData::ImportNamespaceSpecifier(ins) => {
                    let local = self.ast.get_utf8(ins.local(self.ast).name(self.ast));
                    let storage =
                        self.cur_mut()
                            .declare_local_with_const(Cow::Borrowed(local), true, true);
                    self.emit_store_storage(storage, ns_reg);
                    self.emit_live_export_sync(local, ns_reg);
                }
            }
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Compiles `export` with a declaration, `export { ... }`, or `export { ... } from "m"`.
    /// Module linking resolves the exported names, so only a declaration emits code.
    fn compile_export_named(&mut self, exp: ExportNamedDeclaration<B>) -> CompileResult {
        if let Some(decl) = exp.declaration(self.ast) {
            return self.compile_decl(decl);
        }
        if let Some(src_lit) = exp.source(self.ast) {
            let spec_str = self.ast.get_wtf8(src_lit.value(self.ast)).to_string_lossy();
            let is_json = self.has_json_import_attr(exp.attributes(self.ast));
            let spec = self.intern_cow(spec_str);
            self.cold_mut().module_deps.push(ModuleDep {
                spec,
                is_json,
                is_defer: false,
            });
        }
        Ok(())
    }

    fn compile_export_default(&mut self, exp: ExportDefaultDeclaration<B>) -> CompileResult {
        let save = self.cur().next_reg;
        let dst = self.cur_mut().alloc_reg();
        match self
            .ast
            .export_default_declaration_kind_data(exp.declaration(self.ast))
        {
            ExportDefaultDeclarationKindData::Expr(expr) => {
                let name = FnName::Static(Cow::Borrowed("default"));
                self.compile_named_expr_into(expr, dst, Some(name))?;
            }
            ExportDefaultDeclarationKindData::Function(func) => {
                let proto_id =
                    self.compile_function_into(func, None, false, Some(Cow::Borrowed("default")))?;
                self.cur_mut().emit(Instr::MakeClosure { dst, proto_id });
            }
            ExportDefaultDeclarationKindData::Class(cls) => {
                self.compile_class_into(
                    cls,
                    dst,
                    true,
                    Some(FnName::Static(Cow::Borrowed("default"))),
                )?;
            }
            _ => {
                self.cur_mut().emit(Instr::LoadUndef { dst });
            }
        }
        // A named class declaration updates the default export itself, after its static
        // initializers ran.
        let binds_class_name = matches!(
            self.ast
                .export_default_declaration_kind_data(exp.declaration(self.ast)),
            ExportDefaultDeclarationKindData::Class(cls) if cls.id(self.ast).is_some()
        );
        if !binds_class_name {
            let def_id = self.intern_str("default");
            self.cur_mut().emit(Instr::ExportBinding {
                name: def_id,
                val: dst,
            });
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Compiles `export * from "m"` or `export * as ns from "m"`. Module linking resolves
    /// the exported names, so the declaration only records the module request.
    fn compile_export_all(&mut self, exp: ExportAllDeclaration<B>) -> CompileResult {
        let spec_str = self
            .ast
            .get_wtf8(exp.source(self.ast).value(self.ast))
            .to_string_lossy();
        let is_json = self.has_json_import_attr(exp.attributes(self.ast));
        let spec = self.intern_cow(spec_str);
        self.cold_mut().module_deps.push(ModuleDep {
            spec,
            is_json,
            is_defer: false,
        });
        Ok(())
    }

    fn enter_scope(&mut self) {
        self.cur_mut().scope_depth += 1;
    }

    /// Registers the value in `value_reg` as a resource of the `using` scope. The
    /// declaration checks the value and reads its dispose method at this point, and the
    /// disposal of the scope calls that method.
    fn register_using_resource(&mut self, value_reg: u16, is_async: bool) {
        if is_async && self.is_module && self.cur().is_top_level {
            // An `await using` declaration in the module body is a top-level `await`, also
            // when the module scope emits no disposal for it.
            self.cold_mut().module_record.has_top_level_await = true;
        }
        let reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::AddDisposable {
            dst: reg,
            src: value_reg,
            is_async,
        });
        let depth = self.cur().scope_depth;
        let start_pc = self.cur().current_pc();
        let cold = self.cur_mut().cold_mut();
        if cold
            .using_scopes
            .last()
            .is_none_or(|scope| scope.depth != depth)
        {
            let try_depth = cold.try_exclusions.len();
            cold.using_scopes.push(UsingScope {
                depth,
                try_depth,
                resources: Vec::new(),
                exclusions: Vec::new(),
            });
        }
        cold.using_scopes
            .last_mut()
            .unwrap()
            .resources
            .push(UsingResource {
                reg,
                is_async,
                start_pc,
            });
    }

    fn emit_using_scope_exit(&mut self, depth: u32) {
        if self
            .cur()
            .cold()
            .and_then(|c| c.using_scopes.last())
            .is_none_or(|scope| scope.depth != depth)
        {
            return;
        }
        let scope = self.cur_mut().cold_mut().using_scopes.pop().unwrap();
        if scope.resources.is_empty() {
            return;
        }

        let end_pc = self.cur().current_pc();
        let k = scope.resources.len();

        // Normal-exit path: dispose resources in LIFO order.
        let mut normal_pcs = vec![0u32; k];
        for i in (0..k).rev() {
            normal_pcs[i] = self.cur().current_pc();
            let res = scope.resources[i];
            self.cur_mut().emit(Instr::Dispose {
                reg: res.reg,
                is_async: res.is_async,
            });
        }
        let jump_done = self.cur_mut().emit(Instr::Jump { target: 0 });

        // Exceptional-exit path: LIFO disposal ladder preserving the pending exception
        // and chaining disposal failures into SuppressedError(new_error, pending_error).
        let exc_reg = self.cur_mut().alloc_reg();
        let disp_err_reg = self.cur_mut().alloc_reg();
        let mut catch_pcs = vec![0u32; k];
        let mut step_try_pcs = vec![0u32; k];
        let mut step_wrap_pcs = vec![0u32; k];
        for i in (0..k).rev() {
            catch_pcs[i] = self.cur().current_pc();
            step_try_pcs[i] = self.cur().current_pc();
            let res = scope.resources[i];
            self.cur_mut().emit(Instr::Dispose {
                reg: res.reg,
                is_async: res.is_async,
            });
            let jump_next = self.cur_mut().emit(Instr::Jump { target: 0 });
            step_wrap_pcs[i] = self.cur().current_pc();
            self.cur_mut().emit(Instr::MakeSuppressedError {
                dst: exc_reg,
                error: disp_err_reg,
                suppressed: exc_reg,
            });
            let next_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(jump_next, next_pc);
        }
        self.cur_mut().emit(Instr::Throw { val: exc_reg });

        // Return path of a generator: `return()` resumes a suspended generator with a return
        // completion, which leaves this scope. Dispose the resources that are initialized at
        // the suspension point, then continue the return completion outward.
        let mut return_pcs = vec![0u32; k];
        let ret_reg = if self.cur().is_generator {
            let ret_reg = self.cur_mut().alloc_reg();
            for i in (0..k).rev() {
                return_pcs[i] = self.cur().current_pc();
                let res = scope.resources[i];
                self.cur_mut().emit(Instr::Dispose {
                    reg: res.reg,
                    is_async: res.is_async,
                });
            }
            self.emit_generator_return_exit(ret_reg);
            Some(ret_reg)
        } else {
            None
        };

        let done_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(jump_done, done_pc);

        // Install handlers covering each initialized prefix [start_pc_i, next_start_pc).
        let cur = self.cur_mut();
        for i in 0..k {
            let seg_start = scope.resources[i].start_pc;
            let seg_end = if i + 1 < k {
                scope.resources[i + 1].start_pc
            } else {
                end_pc
            };
            cur.push_handlers_excluding(
                seg_start,
                seg_end,
                catch_pcs[i],
                exc_reg,
                &scope.exclusions,
            );
            if let Some(ret_reg) = ret_reg {
                cur.push_return_handlers_excluding(
                    seg_start,
                    seg_end,
                    return_pcs[i],
                    ret_reg,
                    &scope.exclusions,
                );
            }
        }

        // If a disposer throws on the return path, dispose earlier resources with that error
        // pending.
        if ret_reg.is_some() {
            for i in 1..k {
                cur.handlers.push(ExceptionHandler {
                    try_start: return_pcs[i],
                    try_end: return_pcs[i] + 1,
                    catch_pc: catch_pcs[i - 1],
                    catch_reg: exc_reg,
                });
            }
        }

        // If a disposer throws on the normal path, dispose earlier resources with that error pending.
        for i in 1..k {
            cur.handlers.push(ExceptionHandler {
                try_start: normal_pcs[i],
                try_end: normal_pcs[i] + 1,
                catch_pc: catch_pcs[i - 1],
                catch_reg: exc_reg,
            });
        }

        // If a disposer throws on the exceptional path, chain into SuppressedError and continue.
        for i in 0..k {
            cur.handlers.push(ExceptionHandler {
                try_start: step_try_pcs[i],
                try_end: step_try_pcs[i] + 1,
                catch_pc: step_wrap_pcs[i],
                catch_reg: disp_err_reg,
            });
        }
    }

    fn leave_scope(&mut self) {
        let depth = self.cur().scope_depth;
        // Dispose any `using` / `await using` resources declared in this block in LIFO order.
        self.emit_using_scope_exit(depth);
        let cur = self.cur_mut();
        while cur.locals.last().is_some_and(|l| l.scope_depth == depth) {
            cur.locals.pop();
        }
        cur.scope_depth -= 1;
    }

    /// Binds the `let`, `const`, `using`, `await using`, and `class` names that `stmt` declares
    /// in the current scope before the scope's code runs, so closures created earlier in the
    /// scope (such as hoisted function declarations) resolve these names to the scope's
    /// bindings. A `using` declaration still registers its resource when it runs.
    fn predeclare_lexical_stmt(&mut self, stmt: Stmt<B>) {
        let StmtData::Declaration(decl) = self.ast.stmt_data(stmt) else {
            return;
        };
        match self.ast.decl_data(decl) {
            DeclData::VariableDeclaration(vd) => {
                let is_const = match vd.kind(self.ast) {
                    VariableKind::Let => false,
                    VariableKind::Const | VariableKind::Using | VariableKind::AwaitUsing => true,
                    VariableKind::Var => return,
                };
                let mut names = Vec::new();
                self.collect_var_decl_idents(vd, &mut names);
                for HoistedVar { name, captured, .. } in names {
                    self.cur_mut().declare_local_with_const(
                        Cow::Borrowed(name),
                        captured,
                        is_const,
                    );
                }
            }
            DeclData::Class(cls) => {
                if let Some(id) = cls.id(self.ast) {
                    let name = self.ast.get_utf8(id.name(self.ast));
                    let captured = self.is_captured(id.node_id().into_raw());
                    self.cur_mut().declare_local(Cow::Borrowed(name), captured);
                }
            }
            _ => {}
        }
    }

    /// Declares ahead of time the `let`, `const`, `using`, `await using`, and `class` bindings
    /// of `stmts` that a reference can use before the declaration initializes them, and puts
    /// them in their temporal dead zone. Other lexical bindings are declared when their
    /// declaration runs. With `every_ref`, every reference can run before the initialization,
    /// as in the case block of a `switch` statement, where a case clause can skip it.
    fn predeclare_tdz_stmts(&mut self, stmts: SubRange<Stmt<B>>, every_ref: bool) {
        if self.is_fast() {
            return;
        }
        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt) {
                let init_end = self.ast.span(stmt.node_id()).end;
                self.predeclare_tdz_decl(decl, init_end, every_ref);
            }
        }
    }

    /// Declares the bindings of `decl` in their temporal dead zone if a reference can use them
    /// before they are initialized. A class declaration initializes its binding when evaluation
    /// reaches `init_end`. See [`Self::predeclare_tdz_stmts`].
    fn predeclare_tdz_decl(&mut self, decl: Decl<B>, init_end: u32, every_ref: bool) {
        match self.ast.decl_data(decl) {
            DeclData::VariableDeclaration(vd) => {
                self.predeclare_tdz_var_decl(vd, None, every_ref);
            }
            DeclData::Class(cls) => {
                self.predeclare_tdz_class(cls, false, false, init_end, every_ref)
            }
            _ => {}
        }
    }

    fn predeclare_tdz_class(
        &mut self,
        cls: Class<B>,
        is_const: bool,
        captured: bool,
        init_end: u32,
        every_ref: bool,
    ) {
        let Some(id) = cls.id(self.ast) else {
            return;
        };
        // The class binding is initialized before any method, field initializer, or
        // static block can run, so only the references in the class heritage, in the
        // computed keys, and outside the class can use the binding before that.
        let mut safe = Vec::new();
        for id in cls.body(self.ast).body(self.ast).iter() {
            let elem = self.ast.get_node_in_sub_range(id);
            let node = match self.ast.class_element_data(elem) {
                ClassElementData::MethodDefinition(md) => md.value(self.ast).node_id(),
                ClassElementData::PropertyDefinition(pd) => match pd.value(self.ast) {
                    Some(value) => value.node_id(),
                    None => continue,
                },
                ClassElementData::StaticBlock(sb) => sb.node_id(),
                _ => continue,
            };
            safe.push(self.ast.span(node));
        }
        let var = HoistedVar {
            name: self.ast.get_utf8(id.name(self.ast)),
            node: id.node_id().into_raw(),
            captured: captured || self.is_captured(id.node_id().into_raw()),
            annex_b: false,
        };
        self.predeclare_tdz_binding(var, is_const, init_end, &safe, every_ref);
    }

    /// Declares the bindings of the lexical declaration `vd` in their temporal dead zone if a
    /// reference can use them before they are initialized. Each binding is initialized at the
    /// end of its declarator, or at `head_end` in the head of a `for-in` or `for-of` loop.
    fn predeclare_tdz_var_decl(
        &mut self,
        vd: VariableDeclaration<B>,
        head_end: Option<u32>,
        every_ref: bool,
    ) {
        let is_const = match vd.kind(self.ast) {
            VariableKind::Var => return,
            VariableKind::Let => false,
            VariableKind::Const | VariableKind::Using | VariableKind::AwaitUsing => true,
        };
        let mut names = Vec::new();
        let mut safe = Vec::new();
        for id in vd.declarators(self.ast).iter() {
            let d = self.ast.get_node_in_sub_range(id);
            let init_end = head_end.unwrap_or_else(|| self.ast.span(d.node_id()).end);
            names.clear();
            self.collect_pat_idents(d.id(self.ast), &mut names);
            safe.clear();
            if let Some(init) = d.init(self.ast) {
                self.collect_uncalled_fn_spans(init, &mut safe);
            }
            for &var in &names {
                self.predeclare_tdz_binding(var, is_const, init_end, &safe, every_ref);
            }
        }
    }

    /// Collects the spans of the functions that evaluating `expr` creates but does not call:
    /// `expr` itself when it is a function, and the functions among the property values of an
    /// object literal or the elements of an array literal.
    fn collect_uncalled_fn_spans(&self, expr: Expr<B>, out: &mut Vec<Span>) {
        match self.ast.expr_data(expr) {
            ExprData::Function(_) | ExprData::ArrowFunctionExpression(_) => {
                out.push(self.ast.span(expr.node_id()));
            }
            ExprData::ParenthesizedExpression(paren) => {
                self.collect_uncalled_fn_spans(paren.expression(self.ast), out);
            }
            ExprData::ObjectExpression(obj) => {
                for id in obj.properties(self.ast).iter() {
                    let prop = self.ast.get_node_in_sub_range(id);
                    if let ObjectPropertyKindData::ObjectProperty(p) =
                        self.ast.object_property_kind_data(prop)
                    {
                        self.collect_uncalled_fn_spans(p.value(self.ast), out);
                    }
                }
            }
            ExprData::ArrayExpression(arr) => {
                for id in arr.elements(self.ast).iter() {
                    if let Some(el) = self.ast.get_node_in_sub_range(id)
                        && let ArgumentData::Expr(e) = self.ast.argument_data(el)
                    {
                        self.collect_uncalled_fn_spans(e, out);
                    }
                }
            }
            _ => {}
        }
    }

    /// Declares `var` in the current scope and stores the uninitialized sentinel in it, if a
    /// reference can use the binding before evaluation reaches `init_end`.
    fn predeclare_tdz_binding(
        &mut self,
        var: HoistedVar<'a>,
        is_const: bool,
        init_end: u32,
        safe: &[Span],
        every_ref: bool,
    ) {
        if !self.collect_tdz_refs(var.node, init_end, safe, every_ref) {
            return;
        }
        self.cold_mut().tdz_bindings.insert(var.node);
        let storage = self.cur_mut().declare_local_with_const(
            Cow::Borrowed(var.name),
            var.captured,
            is_const,
        );
        let save = self.cur().next_reg;
        let reg = match storage {
            VarStorage::LocalReg(r) => r,
            _ => self.cur_mut().alloc_reg(),
        };
        self.cur_mut().emit(Instr::LoadEmpty { dst: reg });
        self.emit_store_storage(storage, reg);
        self.cur_mut().next_reg = save;
    }

    /// Records the references to the lexical binding declared at the binding identifier
    /// `ident` that can use the binding before it is initialized, and returns whether there
    /// is one.
    ///
    /// Evaluation initializes the binding when it reaches `init_end`. A reference before
    /// `init_end` can run before that, and so can a reference in a function declaration that
    /// is created before that (see [`runs_before`]). A reference inside a span of `safe` runs
    /// after the initialization. With `every_ref`, every reference can run before the
    /// initialization.
    fn collect_tdz_refs(
        &mut self,
        ident: NodeId,
        init_end: u32,
        safe: &[Span],
        every_ref: bool,
    ) -> bool {
        let SemanticData::Full {
            semantic, raw_ast, ..
        } = &self.semantic
        else {
            return false;
        };
        let (semantic, raw_ast) = (*semantic, *raw_ast);
        let Some(sym) = semantic.symbol_of(ident) else {
            return false;
        };
        let decl_scope = semantic.scope_of_symbol(sym);
        let mut found = false;
        for &ref_id in semantic.uses(sym) {
            let reference = semantic.reference(ref_id);
            let start = raw_ast.span(reference.node).start;
            if safe
                .iter()
                .any(|span| span.start <= start && start < span.end)
            {
                continue;
            }
            if every_ref
                || start < init_end
                || runs_before(semantic, raw_ast, reference.scope, decl_scope, init_end)
            {
                self.cold_mut().tdz_refs.insert(reference.node);
                found = true;
            }
        }
        if !found && self.has_eval_ref {
            found = self.eval_can_use_before_init(decl_scope, init_end, safe, every_ref);
        }
        found
    }

    /// Whether a direct eval call can use the binding that is declared in `decl_scope` and
    /// initialized at `init_end` before it is initialized. The eval code can access every
    /// binding that is visible at the call, so the binding must be in its temporal dead zone
    /// then. See [`Self::collect_tdz_refs`].
    fn eval_can_use_before_init(
        &mut self,
        decl_scope: ScopeId,
        init_end: u32,
        safe: &[Span],
        every_ref: bool,
    ) -> bool {
        let SemanticData::Full {
            semantic, raw_ast, ..
        } = &self.semantic
        else {
            return false;
        };
        let (semantic, raw_ast) = (*semantic, *raw_ast);
        let refs = self.cold_mut().eval_refs.take().unwrap_or_else(|| {
            semantic
                .iter_references()
                .filter(|entry| raw_ast.get_utf8(entry.reference.name) == "eval")
                .map(|entry| {
                    let start = raw_ast.span(entry.reference.node).start;
                    (entry.reference.scope, start)
                })
                .collect()
        });
        let found = refs.iter().any(|&(scope, start)| {
            // The call sees the binding only inside the scope that declares it.
            let mut cur = Some(scope);
            while let Some(id) = cur
                && id != decl_scope
            {
                cur = semantic.scope(id).parent;
            }
            cur.is_some()
                && !safe
                    .iter()
                    .any(|span| span.start <= start && start < span.end)
                && (every_ref
                    || start < init_end
                    || runs_before(semantic, raw_ast, scope, decl_scope, init_end))
        });
        self.cold_mut().eval_refs = Some(refs);
        found
    }

    /// Emits a throw of a `ReferenceError` when the reference `node` to `name` uses a
    /// parameter before the parameter is initialized (see [`Self::collect_param_tdz_refs`]).
    /// The code after the throw does not run.
    fn emit_param_tdz_throw(&mut self, node: NodeId, name: &str) {
        let has_param_tdz = self
            .cold
            .as_deref()
            .is_some_and(|c| !c.param_tdz_refs.is_empty() && c.param_tdz_refs.contains(&node));
        if !has_param_tdz {
            return;
        }
        let msg = self.intern_cow(Cow::Owned(format!(
            "Cannot access '{name}' before initialization"
        )));
        self.cur_mut().emit(Instr::ThrowReferenceError { msg });
    }

    /// Returns whether the reference at `node` can use a binding in its temporal dead zone.
    #[inline]
    fn needs_tdz_check(&self, node: NodeId) -> bool {
        self.cold
            .as_deref()
            .is_some_and(|c| !c.tdz_refs.is_empty() && c.tdz_refs.contains(&node))
    }

    /// Emits a check that throws a `ReferenceError` if `reg`, which holds the value of the
    /// binding `name`, holds the uninitialized sentinel.
    fn emit_check_tdz(&mut self, reg: u16, name: &'a str) {
        let name = self.intern_str(name);
        self.cur_mut().emit(Instr::CheckTdz { src: reg, name });
    }

    /// Emits a check that throws a `ReferenceError` if the binding that the reference `node`
    /// to `name` uses is in its temporal dead zone, when the reference can run there.
    fn emit_ref_tdz_check(&mut self, node: NodeId, name: &'a str) {
        self.emit_param_tdz_throw(node, name);
        if !self.needs_tdz_check(node) {
            return;
        }
        if !self.with_applies(name)
            && let Some(VarStorage::LocalReg(r)) = self.cur().lookup_local(name)
        {
            self.emit_check_tdz(r, name);
            return;
        }
        let save = self.cur().next_reg;
        let tmp = self.cur_mut().alloc_reg();
        self.emit_load_var(tmp, name);
        self.emit_check_tdz(tmp, name);
        self.cur_mut().next_reg = save;
    }

    /// Returns the function declaration that `stmt` contributes to the lexically scoped
    /// declarations of its statement list, looking through labels.
    fn block_function_decl(
        &self,
        mut stmt: Stmt<B>,
    ) -> Option<(Function<B>, BindingIdentifier<B>)> {
        while let StmtData::LabeledStatement(labeled) = self.ast.stmt_data(stmt) {
            stmt = labeled.body(self.ast);
        }
        if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
            && let DeclData::Function(func) = self.ast.decl_data(decl)
        {
            return func.id(self.ast).map(|id| (func, id));
        }
        None
    }

    /// Binds the name of the function declaration in `stmt`, if any, in the current block
    /// scope. Returns whether `stmt` declares a function.
    ///
    /// The fast path has no Annex B.3.2 `var` bindings, so it bails on a block-level function.
    fn declare_block_function(&mut self, stmt: Stmt<B>) -> CompileResult<bool> {
        let Some((_, id)) = self.block_function_decl(stmt) else {
            return Ok(false);
        };
        if self.is_fast() {
            return Err(CompileFailure::Bail);
        }
        let name = self.ast.get_utf8(id.name(self.ast));
        let captured = self.is_captured(id.node_id().into_raw());
        self.cur_mut().declare_local(Cow::Borrowed(name), captured);
        Ok(true)
    }

    /// Second pass of BlockDeclarationInstantiation over a statement list whose function names
    /// [`Self::declare_block_function`] bound: initializes each function binding with a
    /// closure, while `pending` counts the functions not yet initialized.
    ///
    /// Lexical names are bound only when declared before a function. The VM has no temporal
    /// dead zone, so a name declared after every function stays unbound until its declaration
    /// runs, and earlier references to it still throw a `ReferenceError`.
    fn instantiate_block_stmt(&mut self, stmt: Stmt<B>, pending: &mut usize) -> CompileResult {
        if *pending == 0 {
            return Ok(());
        }
        let Some((func, id)) = self.block_function_decl(stmt) else {
            self.predeclare_lexical_stmt(stmt);
            return Ok(());
        };
        *pending -= 1;
        let proto_id = self.compile_function_into(func, None, false, None)?;
        let name = self.ast.get_utf8(id.name(self.ast));
        let storage = self
            .cur()
            .lookup_local(name)
            .expect("block function binding must be declared");
        let tmp = self.cur_mut().alloc_reg();
        self.cur_mut()
            .emit(Instr::MakeClosure { dst: tmp, proto_id });
        self.emit_store_storage(storage, tmp);
        self.cur_mut().next_reg = tmp;
        self.cold_mut()
            .hoisted_block_fns
            .insert(id.node_id().into_raw());
        Ok(())
    }

    /// Performs BlockDeclarationInstantiation for the statement list of a block in the
    /// current scope.
    fn instantiate_block_declarations(&mut self, stmts: SubRange<Stmt<B>>) -> CompileResult {
        self.predeclare_tdz_stmts(stmts, false);
        let mut pending = 0;
        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            pending += usize::from(self.declare_block_function(stmt)?);
        }
        for id in stmts.iter() {
            if pending == 0 {
                break;
            }
            let stmt = self.ast.get_node_in_sub_range(id);
            self.instantiate_block_stmt(stmt, &mut pending)?;
        }
        Ok(())
    }

    /// Compiles a statement list that forms its own block scope.
    fn compile_block_body(&mut self, stmts: SubRange<Stmt<B>>) -> CompileResult {
        self.enter_scope();
        self.instantiate_block_declarations(stmts)?;
        for id in stmts.iter() {
            let s = self.ast.get_node_in_sub_range(id);
            self.compile_stmt(s)?;
        }
        self.leave_scope();
        Ok(())
    }

    /// Compiles an `if` clause. A function declaration in a clause (Annex B.3.3) behaves as
    /// if it were the only statement of a block.
    fn compile_if_clause(&mut self, stmt: Stmt<B>) -> CompileResult {
        if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
            && matches!(self.ast.decl_data(decl), DeclData::Function(_))
        {
            self.enter_scope();
            let mut pending = usize::from(self.declare_block_function(stmt)?);
            self.instantiate_block_stmt(stmt, &mut pending)?;
            self.compile_stmt(stmt)?;
            self.leave_scope();
            return Ok(());
        }
        self.compile_stmt(stmt)
    }

    /// Evaluates a block-level function declaration that its block already instantiated.
    /// When Annex B.3.2 gives the function a `var` binding, copies the block-scoped value
    /// into that binding.
    fn emit_annex_b_function_update(&mut self, id: BindingIdentifier<B>) {
        let Some(companion) = self.annex_b_companion(id) else {
            return;
        };
        let SemanticData::Full { semantic, .. } = &self.semantic else {
            return;
        };
        let is_global = !self.local_var_env
            && !self.eval_in_function
            && semantic.scope(semantic.scope_of_symbol(companion)).kind
                == swc_next_ecma_semantic::scope::ScopeKind::Global;
        // The `var` bindings of eval code are in its top-level scope.
        let var_depth = if self.cur().is_top_level && self.eval_top_scope {
            self.eval_level_base + 1
        } else {
            0
        };
        let name = self.ast.get_utf8(id.name(self.ast));
        let Some(src) = self.cur().lookup_local(name) else {
            return;
        };
        let save = self.cur().next_reg;
        let val = match src {
            VarStorage::LocalReg(r) => r,
            VarStorage::LocalCell(slot) => {
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::GetLocalCell { dst: tmp, slot });
                tmp
            }
            VarStorage::Upvalue(idx) => {
                let tmp = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::GetUpval { dst: tmp, idx });
                tmp
            }
        };
        if is_global {
            let name_id = self.intern_str(name);
            self.cur_mut().emit(Instr::SetGlobal {
                name: name_id,
                src: val,
            });
        } else if self.eval_in_function && self.fn_stack.len() == 1 && self.cur().is_top_level {
            // The `var` binding is a binding of the function, or it is in the variable object
            // of the eval call.
            let base = self.eval_level_base;
            let own = self
                .cur()
                .locals
                .iter()
                .find(|b| b.scope_depth <= base && b.name == name)
                .map(|b| b.storage);
            if let Some(target) = own {
                self.emit_store_storage(target, val);
            } else if let Some(var_object) = self.cur().cold().and_then(|c| c.eval_vars.clone()) {
                let obj = self.cur_mut().alloc_reg();
                self.emit_load_lexical_var(obj, &var_object);
                let key = self.intern_str(name);
                let ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(Instr::SetProp { obj, key, val, ic });
            }
        } else if let Some(target) = self
            .cur()
            .locals
            .iter()
            .find(|b| b.scope_depth == var_depth && b.name == name)
            .map(|b| b.storage)
        {
            self.emit_store_storage(target, val);
        }
        self.cur_mut().next_reg = save;
    }

    fn emit_active_disposals_above(&mut self, min_depth: u32) {
        self.emit_active_disposals_between(min_depth, u32::MAX);
    }

    /// Disposes the active `using` scopes whose depth is at least `min_depth` and
    /// less than `max_depth`, innermost first.
    fn emit_active_disposals_between(&mut self, min_depth: u32, max_depth: u32) {
        let Some(cold) = self.cur().cold() else {
            return;
        };
        if cold.using_scopes.is_empty() {
            return;
        }
        let matching_indices: Vec<usize> = cold
            .using_scopes
            .iter()
            .enumerate()
            .rev()
            .filter_map(|(idx, scope)| {
                (scope.depth >= min_depth && scope.depth < max_depth).then_some(idx)
            })
            .collect();
        for idx in matching_indices {
            let resources: Vec<UsingResource> = self.cur().cold().unwrap().using_scopes[idx]
                .resources
                .clone();
            let k = resources.len();
            if k == 0 {
                continue;
            }
            let disp_start = self.cur().current_pc();
            let mut normal_pcs = vec![0u32; k];
            for i in (0..k).rev() {
                normal_pcs[i] = self.cur().current_pc();
                let res = resources[i];
                self.cur_mut().emit(Instr::Dispose {
                    reg: res.reg,
                    is_async: res.is_async,
                });
            }
            if k > 1 {
                let jump_done = self.cur_mut().emit(Instr::Jump { target: 0 });
                let exc_reg = self.cur_mut().alloc_reg();
                let disp_err_reg = self.cur_mut().alloc_reg();
                let mut catch_pcs = vec![0u32; k - 1];
                let mut step_try_pcs = vec![0u32; k - 1];
                let mut step_wrap_pcs = vec![0u32; k - 1];
                for i in (0..k - 1).rev() {
                    catch_pcs[i] = self.cur().current_pc();
                    step_try_pcs[i] = self.cur().current_pc();
                    let res = resources[i];
                    self.cur_mut().emit(Instr::Dispose {
                        reg: res.reg,
                        is_async: res.is_async,
                    });
                    let jump_next = self.cur_mut().emit(Instr::Jump { target: 0 });
                    step_wrap_pcs[i] = self.cur().current_pc();
                    self.cur_mut().emit(Instr::MakeSuppressedError {
                        dst: exc_reg,
                        error: disp_err_reg,
                        suppressed: exc_reg,
                    });
                    let next_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(jump_next, next_pc);
                }
                self.cur_mut().emit(Instr::Throw { val: exc_reg });
                let done_pc = self.cur().current_pc();
                self.cur_mut().patch_jump(jump_done, done_pc);

                let cur = self.cur_mut();
                for i in 1..k {
                    cur.handlers.push(ExceptionHandler {
                        try_start: normal_pcs[i],
                        try_end: normal_pcs[i] + 1,
                        catch_pc: catch_pcs[i - 1],
                        catch_reg: exc_reg,
                    });
                }
                for i in 0..k - 1 {
                    cur.handlers.push(ExceptionHandler {
                        try_start: step_try_pcs[i],
                        try_end: step_try_pcs[i] + 1,
                        catch_pc: step_wrap_pcs[i],
                        catch_reg: disp_err_reg,
                    });
                }
            }
            let disp_end = self.cur().current_pc();
            let cold = self.cur_mut().cold_mut();
            for scope in &mut cold.using_scopes[idx..] {
                scope.exclusions.push((disp_start, disp_end));
            }
            // The `try` statements inside the scope have already been left.
            let try_depth = cold.using_scopes[idx].try_depth;
            for ex in &mut cold.try_exclusions[try_depth..] {
                ex.push((disp_start, disp_end));
            }
        }
    }

    /// Emits the cleanup code for an abrupt completion that leaves the loops at
    /// `loops[loop_from..]` and the `finally` blocks at loop depth `min_loop_depth`
    /// or deeper. The cleanup runs innermost first: the `finally` blocks inside a
    /// loop run before its iterator is closed. With `dispose_depth`, the cleanup also
    /// disposes the active `using` scopes at that depth or deeper, each before the
    /// `finally` blocks and iterator closings that enclose it.
    fn emit_abrupt_cleanup(
        &mut self,
        loop_from: usize,
        min_loop_depth: usize,
        dispose_depth: Option<u32>,
    ) -> CompileResult {
        if self.cur().loops.len() <= loop_from && self.cur().cold().is_none() {
            return Ok(());
        }
        let mut popped = PoppedCleanup {
            finallies: Vec::new(),
            unwinds: Vec::new(),
            loops: Vec::new(),
        };
        let result =
            self.emit_abrupt_cleanup_steps(loop_from, min_loop_depth, dispose_depth, &mut popped);
        let cur = self.cur_mut();
        cur.loops.extend(popped.loops.into_iter().rev());
        if !popped.unwinds.is_empty() || !popped.finallies.is_empty() {
            let cold = cur.cold_mut();
            cold.return_unwind_stack
                .extend(popped.unwinds.into_iter().rev());
            cold.finally_stack
                .extend(popped.finallies.into_iter().rev());
        }
        result
    }

    fn emit_abrupt_cleanup_steps(
        &mut self,
        loop_from: usize,
        min_loop_depth: usize,
        dispose_depth: Option<u32>,
        popped: &mut PoppedCleanup<'a, B>,
    ) -> CompileResult {
        let mut disposals = dispose_depth.map(|_| EmittedDisposals {
            below: u32::MAX,
            steps: Vec::new(),
        });
        // Leave each loop with the loop stack of its own nesting level, so that the
        // `finally` blocks compiled here see only the loops that enclose them.
        while self.cur().loops.len() > loop_from {
            let depth = self.cur().loops.len();
            self.emit_popped_finallies(depth, disposals.as_mut(), popped)?;
            let ctx = self.cur_mut().loops.pop().unwrap();
            if let Some(close) = ctx.iter_close {
                if let Some(disposals) = disposals.as_mut() {
                    self.emit_disposals_down_to(close.scope_depth + 1, disposals);
                }
                self.emit_loop_iter_close(close);
            }
            popped.loops.push(ctx);
        }
        self.emit_popped_finallies(min_loop_depth, disposals.as_mut(), popped)?;
        let (Some(mut disposals), Some(dispose_depth)) = (disposals, dispose_depth) else {
            return Ok(());
        };
        self.emit_disposals_down_to(dispose_depth, &mut disposals);
        // The handlers of a disposed scope must not catch errors from the cleanup
        // code that follows its disposal.
        let end = self.cur().current_pc();
        if let Some(cold) = self.cur_mut().cold.as_deref_mut() {
            for (min_depth, after_pc) in disposals.steps {
                if after_pc < end {
                    for scope in &mut cold.using_scopes {
                        if scope.depth >= min_depth {
                            scope.exclusions.push((after_pc, end));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Disposes the active `using` scopes at depth `min_depth` or deeper that
    /// `disposals` does not already contain.
    fn emit_disposals_down_to(&mut self, min_depth: u32, disposals: &mut EmittedDisposals) {
        if min_depth >= disposals.below {
            return;
        }
        self.emit_active_disposals_between(min_depth, disposals.below);
        disposals.below = min_depth;
        disposals.steps.push((min_depth, self.cur().current_pc()));
    }

    /// Emits the `finally` blocks at loop depth `min_loop_depth` or deeper,
    /// innermost first, and moves their entries to `popped`. With `disposals`, the
    /// `using` scopes inside each `try` block are disposed before its `finally`
    /// block.
    fn emit_popped_finallies(
        &mut self,
        min_loop_depth: usize,
        mut disposals: Option<&mut EmittedDisposals>,
        popped: &mut PoppedCleanup<'a, B>,
    ) -> CompileResult {
        while self
            .cur()
            .cold()
            .and_then(|c| c.finally_stack.last())
            .is_some_and(|top| top.loop_depth >= min_loop_depth)
        {
            let entry = self.cur_mut().cold_mut().finally_stack.pop().unwrap();
            if let Some(disposals) = disposals.as_deref_mut() {
                self.emit_disposals_down_to(entry.scope_depth + 1, disposals);
            }
            if self.cur().is_generator {
                while let Some(unwind) = self.cur_mut().cold_mut().return_unwind_stack.pop() {
                    let is_finally = unwind.is_finally;
                    popped.unwinds.push(unwind);
                    if is_finally {
                        break;
                    }
                }
            }
            popped.finallies.push(entry);
            let fin_start = self.cur().current_pc();
            // The `finally` block is lexically outside the scopes that the jump leaves, so
            // its names must not resolve to their bindings or `with` objects.
            let hidden = self.hide_scopes_inside(entry.scope_depth);
            // The jump already disposed the `using` scopes in `disposals`. A `return`, `break`,
            // or `continue` in the `finally` block must not dispose them again.
            let disposed = disposals
                .as_deref()
                .map(|d| self.hide_using_scopes_from(d.below))
                .unwrap_or_default();
            let res = self.compile_finally_body(entry.stmts);
            self.restore_using_scopes(disposed);
            self.restore_hidden_scopes(hidden);
            res?;
            let fin_end = self.cur().current_pc();
            let cold = self.cur_mut().cold_mut();
            for ex in &mut cold.try_exclusions[entry.try_depth..] {
                ex.push((fin_start, fin_end));
            }
        }
        Ok(())
    }

    /// Removes the active `using` scopes at depth `min_depth` or deeper and returns them.
    /// [`Self::restore_using_scopes`] makes them active again.
    fn hide_using_scopes_from(&mut self, min_depth: u32) -> Vec<UsingScope> {
        let Some(cold) = self.cur_mut().cold.as_deref_mut() else {
            return Vec::new();
        };
        let keep = cold
            .using_scopes
            .iter()
            .position(|scope| scope.depth >= min_depth)
            .unwrap_or(cold.using_scopes.len());
        cold.using_scopes.split_off(keep)
    }

    fn restore_using_scopes(&mut self, scopes: Vec<UsingScope>) {
        if !scopes.is_empty() {
            self.cur_mut().cold_mut().using_scopes.extend(scopes);
        }
    }

    /// Hides the local bindings and the `with` scopes of the current function that are
    /// deeper than `depth`, so that code compiled next resolves names as code at `depth`.
    /// [`Self::restore_hidden_scopes`] makes them visible again.
    fn hide_scopes_inside(&mut self, depth: u32) -> HiddenScopes<'a> {
        let cur = self.cur_mut();
        let mut locals = Vec::new();
        if cur.locals.iter().any(|b| b.scope_depth > depth) {
            let mut idx = 0;
            cur.locals.retain(|b| {
                let hide = b.scope_depth > depth;
                if hide {
                    locals.push((idx, b.clone()));
                }
                idx += 1;
                !hide
            });
        }
        let withs = if let Some(cold) = cur.cold.as_deref_mut() {
            let keep = cold
                .with_scopes
                .iter()
                .position(|w| w.depth > depth)
                .unwrap_or(cold.with_scopes.len());
            cold.with_scopes.split_off(keep)
        } else {
            Vec::new()
        };
        self.active_withs -= withs.len() as u32;
        HiddenScopes { locals, withs }
    }

    /// Makes the bindings and `with` scopes that [`Self::hide_scopes_inside`] hid visible
    /// again.
    fn restore_hidden_scopes(&mut self, hidden: HiddenScopes<'a>) {
        self.active_withs += hidden.withs.len() as u32;
        let cur = self.cur_mut();
        if !hidden.withs.is_empty() {
            cur.cold_mut().with_scopes.extend(hidden.withs);
        }
        for (idx, binding) in hidden.locals {
            cur.locals.insert(idx, binding);
        }
    }

    fn emit_generator_return_exit(&mut self, ret_reg: u16) {
        if let Some(outer) = self.cur().cold().and_then(|c| c.return_unwind_stack.last()) {
            let outer_ret_reg = outer.ret_reg;
            let outer_scope_depth = outer.scope_depth;
            self.emit_active_disposals_above(outer_scope_depth + 1);
            self.cur_mut().emit(Instr::Move {
                dst: outer_ret_reg,
                src: ret_reg,
            });
            let jp = self.cur_mut().emit(Instr::Jump { target: 0 });
            self.cur_mut()
                .cold_mut()
                .return_unwind_stack
                .last_mut()
                .unwrap()
                .exit_jumps
                .push(jp);
        } else {
            self.emit_active_disposals_above(0);
            self.cur_mut().emit(Instr::Return { val: ret_reg });
        }
    }

    /// Emits a return completion with the value in `val`, running the enclosing
    /// cleanup code (iterator closing, disposals, and `finally` blocks) first.
    fn emit_return_completion(&mut self, val: u16) -> CompileResult {
        if self.cur().is_generator
            && self
                .cur()
                .cold()
                .is_some_and(|c| !c.return_unwind_stack.is_empty())
        {
            self.emit_generator_return_exit(val);
            return Ok(());
        }
        self.emit_abrupt_cleanup(0, 0, Some(0))?;
        self.cur_mut().emit(Instr::Return { val });
        Ok(())
    }

    /// Closes the iterator of a loop that control leaves early.
    ///
    /// The closing code is excluded from the exception handlers inside the loop,
    /// so an error from closing does not close the same iterator again.
    fn emit_loop_iter_close(&mut self, close: LoopIterClose) {
        let close_start = self.cur().current_pc();
        if close.is_async {
            self.emit_async_iterator_close(close.iter);
        } else {
            self.cur_mut().emit(Instr::IterClose { iter: close.iter });
        }
        let close_end = self.cur().current_pc();
        if let Some(cold) = self.cur_mut().cold.as_deref_mut() {
            for ex in &mut cold.try_exclusions[close.try_depth..] {
                ex.push((close_start, close_end));
            }
        }
    }

    /// Throws a `TypeError` unless the value in `val` is an object.
    fn emit_require_object(&mut self, val: u16, message: &'static str) {
        let save = self.cur().next_reg;
        let ty_reg = self.cur_mut().alloc_reg();
        let str_reg = self.cur_mut().alloc_reg();
        let eq_reg = self.cur_mut().alloc_reg();
        let null_jump = self.cur_mut().emit(Instr::JumpIfNullish { val, target: 0 });
        self.cur_mut().emit(Instr::TypeOf {
            dst: ty_reg,
            src: val,
        });
        let mut ok_jumps = Vec::with_capacity(2);
        for ty in ["object", "function"] {
            let sid = self.intern_str(ty);
            let idx = self.add_const(ConstValue::Str(sid));
            self.cur_mut().emit(Instr::LoadConst { dst: str_reg, idx });
            self.cur_mut().emit(Instr::StrictEq {
                dst: eq_reg,
                lhs: ty_reg,
                rhs: str_reg,
            });
            ok_jumps.push(self.cur_mut().emit(Instr::JumpIfTrue {
                cond: eq_reg,
                target: 0,
            }));
        }
        let fail_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(null_jump, fail_pc);
        let msg = self.intern_str(message);
        self.cur_mut().emit(Instr::ThrowTypeError { msg });
        let ok_pc = self.cur().current_pc();
        for jp in ok_jumps {
            self.cur_mut().patch_jump(jp, ok_pc);
        }
        self.cur_mut().next_reg = save;
    }

    /// Emits `AsyncIteratorClose(iter, NormalCompletion)`: calls `iter.return()` when
    /// it exists, awaits the result, and requires the awaited result to be an object.
    fn emit_async_iterator_close(&mut self, iter: u16) {
        let save = self.cur().next_reg;
        let method_reg = self.cur_mut().alloc_reg();
        let res_reg = self.cur_mut().alloc_reg();
        let return_key = self.intern_str("return");
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: method_reg,
            obj: iter,
            key: return_key,
            ic,
        });
        let skip = self.cur_mut().emit(Instr::JumpIfNullish {
            val: method_reg,
            target: 0,
        });
        self.cur_mut().emit(Instr::CallWithThis {
            dst: res_reg,
            callee: method_reg,
            this_reg: iter,
            args_start: 0,
            argc: 0,
        });
        self.cur_mut().emit(Instr::Await {
            dst: res_reg,
            val: res_reg,
        });
        self.emit_require_object(res_reg, "Iterator result is not an object");
        let end = self.cur().current_pc();
        self.cur_mut().patch_jump(skip, end);
        self.cur_mut().next_reg = save;
    }

    /// Compiles `yield* arg` into `dst`, delegating `next`, `throw`, and `return`
    /// resumptions to the inner iterator.
    fn compile_yield_star(&mut self, arg: Option<Expr<B>>, dst: u16) -> CompileResult {
        let save = self.cur().next_reg;
        let is_async = self.cur().is_async;
        let src_reg = self.cur_mut().alloc_reg();
        let iter_reg = self.cur_mut().alloc_reg();
        let next_reg = self.cur_mut().alloc_reg();
        let received_reg = self.cur_mut().alloc_reg();
        let res_reg = self.cur_mut().alloc_reg();
        let done_reg = self.cur_mut().alloc_reg();
        let val_reg = self.cur_mut().alloc_reg();
        let method_reg = self.cur_mut().alloc_reg();
        if let Some(arg) = arg {
            self.compile_expr_into(arg, src_reg)?;
        } else {
            self.cur_mut().emit(Instr::LoadUndef { dst: src_reg });
        }
        self.cur_mut().emit(Instr::GetIterator {
            dst: iter_reg,
            src: src_reg,
            is_async,
        });
        let next_key = self.intern_str("next");
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: next_reg,
            obj: iter_reg,
            key: next_key,
            ic,
        });
        self.cur_mut().emit(Instr::LoadUndef { dst: received_reg });
        let not_object = "Iterator result is not an object";
        let done_key = self.intern_str("done");
        let value_key = self.intern_str("value");

        // Normal resumption: innerResult = Call(next, iterator, received).
        let next_pc = self.cur().current_pc();
        self.cur_mut().emit(Instr::CallWithThis {
            dst: res_reg,
            callee: next_reg,
            this_reg: iter_reg,
            args_start: received_reg,
            argc: 1,
        });
        if is_async {
            self.cur_mut().emit(Instr::Await {
                dst: res_reg,
                val: res_reg,
            });
        }
        // `next` and `throw` results: finish the delegation when `done` is true.
        let check_pc = self.cur().current_pc();
        self.emit_require_object(res_reg, not_object);
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: done_reg,
            obj: res_reg,
            key: done_key,
            ic,
        });
        let done_jump = self.cur_mut().emit(Instr::JumpIfTrue {
            cond: done_reg,
            target: 0,
        });
        // Yield the inner result value and wait for the next resumption.
        let yield_value_pc = self.cur().current_pc();
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: val_reg,
            obj: res_reg,
            key: value_key,
            ic,
        });
        let yield_pc = self.cur_mut().emit(Instr::Yield {
            dst: received_reg,
            val: val_reg,
        }) as u32;
        self.cur_mut().emit(Instr::Jump { target: next_pc });

        // Throw resumption: forward to `iterator.throw`, or close the iterator and
        // throw a TypeError when it has no `throw` method.
        let throw_pc = self.cur().current_pc();
        self.cur_mut().handlers.push(ExceptionHandler {
            try_start: yield_pc,
            try_end: yield_pc + 1,
            catch_pc: throw_pc,
            catch_reg: received_reg,
        });
        let throw_key = self.intern_str("throw");
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: method_reg,
            obj: iter_reg,
            key: throw_key,
            ic,
        });
        let no_throw_jump = self.cur_mut().emit(Instr::JumpIfNullish {
            val: method_reg,
            target: 0,
        });
        self.cur_mut().emit(Instr::CallWithThis {
            dst: res_reg,
            callee: method_reg,
            this_reg: iter_reg,
            args_start: received_reg,
            argc: 1,
        });
        if is_async {
            self.cur_mut().emit(Instr::Await {
                dst: res_reg,
                val: res_reg,
            });
        }
        self.cur_mut().emit(Instr::Jump { target: check_pc });
        let no_throw_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(no_throw_jump, no_throw_pc);
        if is_async {
            self.emit_async_iterator_close(iter_reg);
        } else {
            self.cur_mut().emit(Instr::IterClose { iter: iter_reg });
        }
        let msg = self.intern_str("The iterator does not provide a 'throw' method");
        self.cur_mut().emit(Instr::ThrowTypeError { msg });

        // Return resumption: forward to `iterator.return`, or return directly when
        // the iterator has no `return` method.
        let return_pc = self.cur().current_pc();
        self.cur_mut().return_handlers.push(ReturnHandler {
            try_start: yield_pc,
            try_end: yield_pc + 1,
            handler_pc: return_pc,
            ret_reg: received_reg,
        });
        let return_key = self.intern_str("return");
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: method_reg,
            obj: iter_reg,
            key: return_key,
            ic,
        });
        let no_return_jump = self.cur_mut().emit(Instr::JumpIfNullish {
            val: method_reg,
            target: 0,
        });
        self.cur_mut().emit(Instr::CallWithThis {
            dst: res_reg,
            callee: method_reg,
            this_reg: iter_reg,
            args_start: received_reg,
            argc: 1,
        });
        if is_async {
            self.cur_mut().emit(Instr::Await {
                dst: res_reg,
                val: res_reg,
            });
        }
        self.emit_require_object(res_reg, not_object);
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: done_reg,
            obj: res_reg,
            key: done_key,
            ic,
        });
        self.cur_mut().emit(Instr::JumpIfFalse {
            cond: done_reg,
            target: yield_value_pc,
        });
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: val_reg,
            obj: res_reg,
            key: value_key,
            ic,
        });
        if is_async {
            self.cur_mut().emit(Instr::Await {
                dst: val_reg,
                val: val_reg,
            });
        }
        self.emit_return_completion(val_reg)?;
        let no_return_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(no_return_jump, no_return_pc);
        if is_async {
            self.cur_mut().emit(Instr::Await {
                dst: received_reg,
                val: received_reg,
            });
        }
        self.emit_return_completion(received_reg)?;

        // Normal completion: the value of `yield*` is the final inner result value.
        let done_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(done_jump, done_pc);
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst,
            obj: res_reg,
            key: value_key,
            ic,
        });
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Compiles a `with` statement (ECMA-262 14.11.2). A hidden local binding holds the
    /// binding object of its object environment, so closures in the body capture it like any
    /// other binding, and each reference inside the body looks the binding object up first
    /// (see [`Self::emit_resolve_with`]).
    fn compile_with(&mut self, with_stmt: WithStatement<B>) -> CompileResult {
        let save = self.cur().next_reg;
        let obj_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(with_stmt.object(self.ast), obj_reg)?;
        self.cur_mut().emit(Instr::EnterWith { obj: obj_reg });
        if let Some(comp_reg) = self.cur().completion_reg {
            self.cur_mut().emit(Instr::LoadUndef { dst: comp_reg });
        }
        self.enter_scope();
        let depth = self.cur().scope_depth;
        let binding = format!("%with{}", self.next_synth_id);
        self.next_synth_id += 1;
        let captured = self.with_has_closure(with_stmt);
        let storage = self.cur_mut().declare_binding(
            Cow::Owned(binding.clone()),
            captured,
            BindingKind::Const,
        );
        self.emit_store_storage(storage, obj_reg);
        self.cur_mut().cold_mut().with_scopes.push(WithScope {
            depth,
            binding,
            implicit: false,
        });
        self.active_withs += 1;
        let res = self.compile_stmt(with_stmt.body(self.ast));
        self.active_withs -= 1;
        self.cur_mut().cold_mut().with_scopes.pop();
        self.leave_scope();
        self.cur_mut().next_reg = save;
        res
    }

    /// Whether the body of `with_stmt` contains a function, a class, or a static block, whose
    /// code can capture the binding object of the `with` statement.
    fn with_has_closure(&mut self, with_stmt: WithStatement<B>) -> bool {
        let SemanticData::Full { semantic, .. } = &self.semantic else {
            return true;
        };
        let semantic = *semantic;
        let Some(with_scope) = semantic.scope_of(with_stmt.node_id().into_raw()) else {
            return true;
        };
        let scopes = self.cold_mut().with_closure_scopes.get_or_insert_with(|| {
            let mut scopes = FxHashSet::default();
            for entry in semantic.iter_scopes() {
                if matches!(entry.scope.kind, ScopeKind::Block | ScopeKind::With) {
                    continue;
                }
                let mut parent = entry.scope.parent;
                while let Some(id) = parent {
                    let scope = semantic.scope(id);
                    if scope.kind == ScopeKind::With && !scopes.insert(id) {
                        // The outer `with` scopes of `id` are already in the set.
                        break;
                    }
                    parent = scope.parent;
                }
            }
            scopes
        });
        scopes.contains(&with_scope)
    }

    fn compile_stmt(&mut self, stmt: Stmt<B>) -> CompileResult {
        match self.ast.stmt_data(stmt) {
            StmtData::EmptyStatement(_) | StmtData::DebuggerStatement(_) => Ok(()),
            StmtData::BlockStatement(block) => self.compile_block_body(block.body(self.ast)),
            StmtData::ExpressionStatement(expr_stmt) => {
                let expr = expr_stmt.expression(self.ast);
                if let Some(comp_reg) = self.cur().completion_reg {
                    self.compile_expr_into(expr, comp_reg)?;
                } else {
                    let save = self.cur().next_reg;
                    let dst = self.cur_mut().alloc_reg();
                    self.compile_expr_for_effect(expr, dst)?;
                    self.cur_mut().next_reg = save;
                }
                Ok(())
            }
            StmtData::Declaration(decl) => self.compile_decl(decl),
            StmtData::IfStatement(if_stmt) => {
                self.reset_completion();
                let jump_else = self.compile_jump_if_false(if_stmt.test(self.ast), 0)?;

                self.compile_if_clause(if_stmt.consequent(self.ast))?;

                if let Some(alt) = if_stmt.alternate(self.ast) {
                    let jump_end = self.cur_mut().emit(Instr::Jump { target: 0 });
                    let else_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(jump_else, else_pc);
                    self.compile_if_clause(alt)?;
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
                let label = self.ast.get_utf8(labeled.label(self.ast).name(self.ast));
                let body = labeled.body(self.ast);
                match self.ast.stmt_data(body) {
                    StmtData::WhileStatement(w) => self.compile_while(w, Some(label)),
                    StmtData::DoWhileStatement(dw) => self.compile_do_while(dw, Some(label)),
                    StmtData::ForStatement(f) => self.compile_for(f, Some(label)),
                    StmtData::ForOfStatement(fof) => self.compile_for_of(fof, Some(label)),
                    StmtData::ForInStatement(fin) => self.compile_for_in(fin, Some(label)),
                    StmtData::SwitchStatement(sw) => self.compile_switch(sw, Some(label)),
                    _ => {
                        let scope_depth = self.cur().scope_depth;
                        self.cur_mut().loops.push(LoopContext {
                            label: Some(label),
                            break_jumps: Vec::new(),
                            continue_jumps: Vec::new(),
                            is_switch: true,
                            scope_depth,
                            label_only: true,
                            iter_close: None,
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
                    .map(|l| self.ast.get_utf8(l.name(self.ast)));
                let target_idx = if let Some(lbl) = target_label {
                    self.cur().loops.iter().rposition(|c| c.label == Some(lbl))
                } else {
                    self.cur().loops.iter().rposition(|c| !c.label_only)
                };
                if let Some(idx) = target_idx {
                    let dispose_depth = self.cur().loops[idx].scope_depth + 1;
                    self.emit_abrupt_cleanup(idx, idx + 1, Some(dispose_depth))?;
                    let jp = self.cur_mut().emit(Instr::Jump { target: 0 });
                    self.cur_mut().loops[idx].break_jumps.push(jp);
                    Ok(())
                } else if self.is_fast() {
                    Err(CompileFailure::Bail)
                } else {
                    Err(CompileFailure::error(
                        "SyntaxError: Illegal break statement",
                    ))
                }
            }
            StmtData::ContinueStatement(cont) => {
                let target_label = cont
                    .label(self.ast)
                    .map(|l| self.ast.get_utf8(l.name(self.ast)));
                let target_idx = if let Some(lbl) = target_label {
                    self.cur()
                        .loops
                        .iter()
                        .rposition(|c| !c.is_switch && c.label == Some(lbl))
                } else {
                    self.cur().loops.iter().rposition(|c| !c.is_switch)
                };
                if let Some(idx) = target_idx {
                    let dispose_depth = self.cur().loops[idx].scope_depth + 1;
                    self.emit_abrupt_cleanup(idx + 1, idx + 1, Some(dispose_depth))?;
                    let jp = self.cur_mut().emit(Instr::Jump { target: 0 });
                    self.cur_mut().loops[idx].continue_jumps.push(jp);
                    Ok(())
                } else if self.is_fast() {
                    Err(CompileFailure::Bail)
                } else {
                    Err(CompileFailure::error(
                        "SyntaxError: Illegal continue statement",
                    ))
                }
            }
            StmtData::ReturnStatement(ret) => {
                if self.is_fast() && self.cur().is_top_level {
                    return Err(CompileFailure::Bail);
                }
                let save = self.cur().next_reg;
                let cur = self.cur();
                let direct_return = cur.cold().is_none_or(|c| {
                    c.finally_stack.is_empty()
                        && c.using_scopes.is_empty()
                        && c.return_unwind_stack.is_empty()
                }) && !cur.loops.iter().any(|l| l.iter_close.is_some())
                    && !(cur.is_async && cur.is_generator);
                if direct_return && let Some(arg) = ret.argument(self.ast) {
                    let val = self.compile_operand(arg)?;
                    self.cur_mut().emit(Instr::Return { val });
                    self.cur_mut().next_reg = save;
                    return Ok(());
                }
                let dst = self.cur_mut().alloc_reg();
                if let Some(arg) = ret.argument(self.ast) {
                    self.compile_expr_into(arg, dst)?;
                    if self.cur().is_async && self.cur().is_generator {
                        self.cur_mut().emit(Instr::Await { dst, val: dst });
                    }
                } else {
                    self.cur_mut().emit(Instr::LoadUndef { dst });
                }
                self.emit_return_completion(dst)?;
                self.cur_mut().next_reg = save;
                Ok(())
            }
            StmtData::ThrowStatement(thr) => {
                let save = self.cur().next_reg;
                let val = self.compile_operand(thr.argument(self.ast))?;
                self.cur_mut().emit(Instr::Throw { val });
                self.cur_mut().next_reg = save;
                Ok(())
            }
            StmtData::TryStatement(try_stmt) => self.compile_try(try_stmt),
            StmtData::WithStatement(with_stmt) => self.compile_with(with_stmt),
            StmtData::ImportDeclaration(imp) => self.compile_import_decl(imp),
            StmtData::ExportNamedDeclaration(exp) => self.compile_export_named(exp),
            StmtData::ExportDefaultDeclaration(exp) => self.compile_export_default(exp),
            StmtData::ExportAllDeclaration(exp) => self.compile_export_all(exp),
            _ => Err(CompileFailure::error(
                "Unsupported statement syntax in SJE v1",
            )),
        }
    }

    fn compile_decl(&mut self, decl: Decl<B>) -> CompileResult {
        match self.ast.decl_data(decl) {
            DeclData::VariableDeclaration(var_decl) => self.compile_var_decl(var_decl),
            DeclData::Function(func) => {
                if self.is_fast() {
                    return Err(CompileFailure::Bail);
                }
                if let Some(id) = func.id(self.ast)
                    && self.cold.as_deref().is_some_and(|c| {
                        !c.hoisted_block_fns.is_empty()
                            && c.hoisted_block_fns.contains(&id.node_id().into_raw())
                    })
                {
                    self.emit_annex_b_function_update(id);
                    return Ok(());
                }
                let proto_id = self.compile_function_into(func, None, false, None)?;
                if let Some(id) = func.id(self.ast) {
                    let name = self.ast.get_utf8(id.name(self.ast));
                    if self.cur().is_top_level && self.cur().scope_depth == 0 {
                        let tmp = self.cur_mut().alloc_reg();
                        self.cur_mut()
                            .emit(Instr::MakeClosure { dst: tmp, proto_id });
                        let name_id = self.intern_str(name);
                        self.cur_mut().emit(Instr::SetGlobal {
                            name: name_id,
                            src: tmp,
                        });
                        self.cur_mut().next_reg = tmp;
                    } else {
                        let captured = self.is_captured(id.node_id().into_raw());
                        let storage = self.cur_mut().declare_local(Cow::Borrowed(name), captured);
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
                let locals_len = self.cur().locals.len();
                let dst = self.cur_mut().alloc_reg();
                self.compile_class_into(cls, dst, true, None)?;
                // The declaration can bind the class name to a register after `dst`.
                // Keep that register allocated so that later code does not reuse it.
                let binding_end = self.cur().locals[locals_len..]
                    .iter()
                    .filter_map(|b| match b.storage {
                        VarStorage::LocalReg(reg) => Some(reg + 1),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(save);
                self.cur_mut().next_reg = save.max(binding_end);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Whether a `var` declaration of `name` in the current scope binds a global: in script
    /// code outside functions, unless a binding such as a catch parameter shadows the name.
    fn script_var_is_global(&self, name: &str) -> bool {
        !self.is_module
            && !self.local_var_env
            && self.fn_stack.len() == 1
            && self.cur().is_top_level
            && self.cur().lookup_local(name).is_none()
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

    fn compile_var_decl(&mut self, var_decl: VariableDeclaration<B>) -> CompileResult {
        let kind = var_decl.kind(self.ast);
        if self.is_fast() && !matches!(kind, VariableKind::Let | VariableKind::Const) {
            return Err(CompileFailure::Bail);
        }
        let is_const = matches!(
            kind,
            VariableKind::Const | VariableKind::Using | VariableKind::AwaitUsing
        );
        let is_using = matches!(kind, VariableKind::Using | VariableKind::AwaitUsing);
        let is_async_using = kind == VariableKind::AwaitUsing;
        let is_global_top = self.cur().is_top_level && self.cur().scope_depth == 0;

        for id in var_decl.declarators(self.ast).iter() {
            let decl = self.ast.get_node_in_sub_range(id);
            let pat = decl.id(self.ast);
            let init = decl.init(self.ast);

            // Fast path for simple `let`/`const`/`var`/`using` binding
            if let BindingPatternData::BindingIdentifier(ident) = self.ast.binding_pattern_data(pat)
            {
                let name = self.ast.get_utf8(ident.name(self.ast));
                if self.is_fast() && name == "let" {
                    return Err(CompileFailure::Bail);
                }
                let binding_fn_name = Some(FnName::Static(Cow::Borrowed(name)));
                // A `var` initializer inside a `with` statement assigns to the reference that
                // the name resolves to before the initializer runs.
                if kind == VariableKind::Var
                    && let Some(expr) = init
                {
                    let save = self.cur().next_reg;
                    if let Some(base) = self.emit_resolve_with(name) {
                        let tmp = self.cur_mut().alloc_reg();
                        self.compile_named_expr_into(expr, tmp, binding_fn_name)?;
                        self.emit_store_resolved_var(base, name, tmp)?;
                        self.cur_mut().next_reg = save;
                        continue;
                    }
                }
                if kind == VariableKind::Var && self.eval_var_is_function_binding(name) {
                    // `var x;` does nothing: the instantiation of the eval code created the
                    // binding.
                    if let Some(expr) = init {
                        let save = self.cur().next_reg;
                        let tmp = self.cur_mut().alloc_reg();
                        self.compile_named_expr_into(expr, tmp, binding_fn_name)?;
                        self.emit_store_var(name, tmp)?;
                        self.cur_mut().next_reg = save;
                    }
                    continue;
                }
                let is_global =
                    is_global_top || (kind == VariableKind::Var && self.script_var_is_global(name));
                if is_global && !is_using {
                    if let SemanticData::Fast(fast) = &mut self.semantic {
                        fast.insert_top_binding(name)?;
                    }
                    let save = self.cur().next_reg;
                    let tmp = self.cur_mut().alloc_reg();
                    let name_id = self.intern_str(name);
                    if let Some(expr) = init {
                        self.compile_named_expr_into(expr, tmp, binding_fn_name.clone())?;
                    } else if kind == VariableKind::Var {
                        // `var x;` does nothing: the instantiation of the script created the
                        // binding, and an existing global keeps its value.
                        self.cur_mut().next_reg = save;
                        continue;
                    } else {
                        self.cur_mut().emit(Instr::LoadUndef { dst: tmp });
                    }
                    // The declaration of a `let` or `const` binding initializes it.
                    let init = if kind == VariableKind::Var {
                        Instr::SetGlobal {
                            name: name_id,
                            src: tmp,
                        }
                    } else {
                        Instr::InitGlobal {
                            name: name_id,
                            src: tmp,
                        }
                    };
                    self.cur_mut().emit(init);
                    if is_const {
                        self.const_globals.insert(name);
                    }
                    self.cur_mut().next_reg = save;
                } else {
                    let sync_export = self.is_module
                        && self.cur().is_top_level
                        && (self.cur().scope_depth == 1
                            || (kind == VariableKind::Var
                                && self.resolves_to_module_top_binding(name)));
                    // Reuse hoisted `var` slot if already declared at current function scope,
                    // or pre-declared module top-level binding cell on `<module_init>`.
                    let reuse_var = kind == VariableKind::Var
                        && (self.cur().lookup_local(name).is_some()
                            || (self.is_module
                                && self.cur().is_top_level
                                && self.resolves_to_module_top_binding(name)));
                    let existing = if sync_export {
                        self.resolve_variable(name)
                    } else if kind == VariableKind::Var {
                        self.cur().lookup_local(name)
                    } else {
                        None
                    };
                    let storage = match existing {
                        Some(s) => s,
                        None => {
                            let captured = self.is_captured(ident.node_id().into_raw());
                            if self.is_fast() {
                                self.cur_mut().declare_local_fast(
                                    Cow::Borrowed(name),
                                    captured,
                                    is_const,
                                )?
                            } else {
                                self.cur_mut().declare_local_with_const(
                                    Cow::Borrowed(name),
                                    captured,
                                    is_const,
                                )
                            }
                        }
                    };
                    if self.is_fast() {
                        // The initializer must not reference the new binding.
                        let cur = self.cur_mut();
                        cur.uninit_name = Some(name);
                        cur.uninit_hit.set(false);
                    }
                    match storage {
                        VarStorage::LocalReg(r) => {
                            if let Some(expr) = init
                                && (reuse_var
                                    || self.cold.as_deref().is_some_and(|c| {
                                        c.tdz_bindings.contains(&ident.node_id().into_raw())
                                    }))
                            {
                                // The initializer can observe the previous value of a hoisted
                                // variable or the TDZ sentinel until evaluation completes.
                                let save = self.cur().next_reg;
                                let tmp = self.cur_mut().alloc_reg();
                                self.compile_named_expr_into(expr, tmp, binding_fn_name.clone())?;
                                self.cur_mut().emit(Instr::Move { dst: r, src: tmp });
                                self.cur_mut().next_reg = save;
                            } else if let Some(expr) = init {
                                self.compile_named_expr_into(expr, r, binding_fn_name.clone())?;
                            } else if !reuse_var {
                                self.cur_mut().emit(Instr::LoadUndef { dst: r });
                            }
                            if sync_export {
                                self.emit_live_export_sync(name, r);
                            }
                            if is_using {
                                self.register_using_resource(r, is_async_using);
                            }
                        }
                        VarStorage::LocalCell(slot) => {
                            if init.is_some() || !reuse_var {
                                let save = self.cur().next_reg;
                                let tmp = self.cur_mut().alloc_reg();
                                if let Some(expr) = init {
                                    self.compile_named_expr_into(
                                        expr,
                                        tmp,
                                        binding_fn_name.clone(),
                                    )?;
                                } else {
                                    self.cur_mut().emit(Instr::LoadUndef { dst: tmp });
                                }
                                self.cur_mut().emit(Instr::SetLocalCell { slot, src: tmp });
                                if sync_export {
                                    self.emit_live_export_sync(name, tmp);
                                }
                                if is_using {
                                    let keep_reg = self.cur_mut().alloc_reg();
                                    self.cur_mut().emit(Instr::Move {
                                        dst: keep_reg,
                                        src: tmp,
                                    });
                                    self.register_using_resource(keep_reg, is_async_using);
                                } else {
                                    self.cur_mut().next_reg = save;
                                }
                            } else if sync_export && self.is_exported_local(name) {
                                let save = self.cur().next_reg;
                                let tmp = self.cur_mut().alloc_reg();
                                self.cur_mut().emit(Instr::GetLocalCell { dst: tmp, slot });
                                self.emit_live_export_sync(name, tmp);
                                self.cur_mut().next_reg = save;
                            }
                        }
                        VarStorage::Upvalue(idx) => {
                            if init.is_some() || !reuse_var {
                                let save = self.cur().next_reg;
                                let tmp = self.cur_mut().alloc_reg();
                                if let Some(expr) = init {
                                    self.compile_named_expr_into(
                                        expr,
                                        tmp,
                                        binding_fn_name.clone(),
                                    )?;
                                } else {
                                    self.cur_mut().emit(Instr::LoadUndef { dst: tmp });
                                }
                                self.cur_mut().emit(Instr::SetUpval { idx, src: tmp });
                                if sync_export {
                                    self.emit_live_export_sync(name, tmp);
                                }
                                if is_using {
                                    let keep_reg = self.cur_mut().alloc_reg();
                                    self.cur_mut().emit(Instr::Move {
                                        dst: keep_reg,
                                        src: tmp,
                                    });
                                    self.register_using_resource(keep_reg, is_async_using);
                                } else {
                                    self.cur_mut().next_reg = save;
                                }
                            }
                        }
                    }
                    if self.is_fast() {
                        let cur = self.cur_mut();
                        cur.uninit_name = None;
                        if cur.uninit_hit.get() {
                            return Err(CompileFailure::Bail);
                        }
                    }
                }
                continue;
            }

            if self.is_fast() {
                return Err(CompileFailure::Bail);
            }

            // Destructuring binding pattern
            let save = self.cur().next_reg;
            let locals_before = self.cur().locals.len();
            let val_reg = self.cur_mut().alloc_reg();
            if let Some(expr) = init {
                self.compile_expr_into(expr, val_reg)?;
            } else {
                self.cur_mut().emit(Instr::LoadUndef { dst: val_reg });
            }
            self.bind_pattern_with_kind(
                pat,
                val_reg,
                is_global_top,
                true,
                kind == VariableKind::Var,
                is_const,
            )?;
            // Keep the registers when the pattern declared new locals, for example in a
            // `for (let { a } = o; ...)` head, where the bindings are not hoisted.
            if self.cur().locals.len() == locals_before {
                self.cur_mut().next_reg = save;
            }
        }
        Ok(())
    }

    /// Emits the handler that closes the iterator of an array pattern when the code in
    /// `protected` throws, and rethrows. The handler runs `IteratorClose` with a throw
    /// completion: it skips a finished iterator and ignores an error from closing, in favor
    /// of the original exception. The registers `done_reg` and `err_reg` are free there.
    fn emit_array_pattern_close_handler(
        &mut self,
        protected: &[(u32, u32)],
        iter_reg: u16,
        done_reg: u16,
        err_reg: u16,
    ) {
        let skip_handler = self.cur_mut().emit(Instr::Jump { target: 0 });
        let catch_pc = self.cur().current_pc();
        for &(try_start, try_end) in protected {
            self.cur_mut().handlers.push(ExceptionHandler {
                try_start,
                try_end,
                catch_pc,
                catch_reg: err_reg,
            });
        }
        let rethrow_jump = self.cur_mut().emit(Instr::JumpIfTrue {
            cond: done_reg,
            target: 0,
        });
        let close_start = self.cur().current_pc();
        self.cur_mut().emit(Instr::IterClose { iter: iter_reg });
        let close_end = self.cur().current_pc();
        self.cur_mut().handlers.push(ExceptionHandler {
            try_start: close_start,
            try_end: close_end,
            catch_pc: close_end,
            catch_reg: done_reg,
        });
        self.cur_mut().patch_jump(rethrow_jump, close_end);
        self.cur_mut().emit(Instr::Throw { val: err_reg });
        let after = self.cur().current_pc();
        self.cur_mut().patch_jump(skip_handler, after);
    }

    fn bind_pattern(
        &mut self,
        pat: BindingPattern<B>,
        val_reg: u16,
        is_global_top: bool,
        declare: bool,
    ) -> CompileResult {
        self.bind_pattern_with_kind(pat, val_reg, is_global_top, declare, false, false)
    }

    fn bind_pattern_with_kind(
        &mut self,
        pat: BindingPattern<B>,
        val_reg: u16,
        is_global_top: bool,
        declare: bool,
        is_var: bool,
        is_const: bool,
    ) -> CompileResult {
        match self.ast.binding_pattern_data(pat) {
            BindingPatternData::BindingIdentifier(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast));
                if declare {
                    if is_var && self.eval_var_is_function_binding(name) {
                        self.emit_store_var(name, val_reg)?;
                    } else if is_global_top || (is_var && self.script_var_is_global(name)) {
                        let name_id = self.intern_str(name);
                        let init = if is_var {
                            Instr::SetGlobal {
                                name: name_id,
                                src: val_reg,
                            }
                        } else {
                            Instr::InitGlobal {
                                name: name_id,
                                src: val_reg,
                            }
                        };
                        self.cur_mut().emit(init);
                        if is_const {
                            self.const_globals.insert(name);
                        }
                    } else {
                        let sync_export = self.is_module
                            && self.cur().is_top_level
                            && (self.cur().scope_depth == 1
                                || (is_var && self.resolves_to_module_top_binding(name)));
                        let existing = if sync_export {
                            self.resolve_variable(name)
                        } else if is_var {
                            self.cur().lookup_local(name)
                        } else if self.cur().in_formal_params {
                            // `predeclare_param_bindings` already bound a captured name.
                            self.cur()
                                .lookup_local(name)
                                .filter(|s| matches!(s, VarStorage::LocalCell(_)))
                        } else {
                            None
                        };
                        let storage = match existing {
                            Some(s) => s,
                            None => {
                                let captured = self.is_captured(ident.node_id().into_raw());
                                self.cur_mut().declare_local_with_const(
                                    Cow::Borrowed(name),
                                    captured,
                                    is_const,
                                )
                            }
                        };
                        self.emit_store_storage(storage, val_reg);
                        if sync_export {
                            self.emit_live_export_sync(name, val_reg);
                        }
                    }
                } else {
                    self.emit_ref_tdz_check(ident.node_id().into_raw(), name);
                    self.emit_store_var(name, val_reg)?;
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
                let fn_name = self.binding_target_fn_name(assign.left(self.ast));
                self.compile_named_expr_into(assign.right(self.ast), resolved, fn_name)?;
                let after = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, after);
                self.bind_pattern_with_kind(
                    assign.left(self.ast),
                    resolved,
                    is_global_top,
                    declare,
                    is_var,
                    is_const,
                )?;
                // Registers that the target allocated for new local bindings must stay
                // reserved.
                if !declare {
                    self.cur_mut().next_reg = save;
                }
                Ok(())
            }
            BindingPatternData::ArrayPattern(arr_pat) => {
                let save_outer = self.cur().next_reg;
                let iter_reg = self.cur_mut().alloc_reg();
                let done_reg = self.cur_mut().alloc_reg();
                let item_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::GetIterator {
                    dst: iter_reg,
                    src: val_reg,
                    is_async: false,
                });
                self.cur_mut().emit(Instr::LoadFalse { dst: done_reg });
                // Code that binds an element is protected by a handler that closes the
                // iterator. A step is not, because an error from it marks the iterator done.
                let mut protected_start = self.cur().current_pc();
                let mut protected: Vec<(u32, u32)> = Vec::new();
                for id in arr_pat.elements(self.ast).iter() {
                    let elem = self.ast.get_node_in_sub_range(id);
                    // ECMA-262 IteratorDestructuringAssignmentEvaluation evaluates a member
                    // target reference before it steps the iterator and evaluates the
                    // initializer.
                    let save_elem = self.cur().next_reg;
                    let member_elem = match elem {
                        Some(sub_pat) if !declare => self.member_destructuring_element(sub_pat),
                        _ => None,
                    };
                    let member_ref = match member_elem {
                        Some((mem, init)) => {
                            Some((self.compile_member_target_reference(mem)?, init))
                        }
                        None => None,
                    };
                    let skip_step = self.cur_mut().emit(Instr::JumpIfTrue {
                        cond: done_reg,
                        target: 0,
                    });
                    let step_pc = self.cur().current_pc();
                    protected.push((protected_start, step_pc));
                    self.cur_mut().emit(Instr::IterStep {
                        dst_val: item_reg,
                        dst_done: done_reg,
                        iter: iter_reg,
                    });
                    protected_start = step_pc + 1;
                    let after_step = self.cur_mut().emit(Instr::JumpIfFalse {
                        cond: done_reg,
                        target: 0,
                    });
                    let done_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(skip_step, done_pc);
                    self.cur_mut().emit(Instr::LoadUndef { dst: item_reg });
                    let bind_pc = self.cur().current_pc();
                    self.cur_mut().patch_jump(after_step, bind_pc);
                    if let Some((target, init)) = member_ref {
                        self.emit_member_element_store(target, init, item_reg)?;
                        self.cur_mut().next_reg = save_elem;
                    } else if let Some(sub_pat) = elem {
                        self.bind_pattern_with_kind(
                            sub_pat,
                            item_reg,
                            is_global_top,
                            declare,
                            is_var,
                            is_const,
                        )?;
                    }
                }
                if let Some(rest) = arr_pat.rest(self.ast) {
                    let target = rest.argument(self.ast);
                    // ECMA-262 IteratorDestructuringAssignmentEvaluation evaluates a member
                    // rest target reference before it collects the remaining values.
                    let member_target = if declare {
                        None
                    } else {
                        self.member_assignment_target(target)
                    };
                    let member_ref = match member_target {
                        Some(mem) => Some(self.compile_member_target_reference(mem)?),
                        None => None,
                    };
                    let rest_reg = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::NewArray {
                        dst: rest_reg,
                        start: 0,
                        count: 0,
                    });
                    let rest_loop = self.cur().current_pc();
                    let exit_rest = self.cur_mut().emit(Instr::JumpIfTrue {
                        cond: done_reg,
                        target: 0,
                    });
                    let step_pc = self.cur().current_pc();
                    protected.push((protected_start, step_pc));
                    self.cur_mut().emit(Instr::IterStep {
                        dst_val: item_reg,
                        dst_done: done_reg,
                        iter: iter_reg,
                    });
                    protected_start = step_pc + 1;
                    let exit_rest2 = self.cur_mut().emit(Instr::JumpIfTrue {
                        cond: done_reg,
                        target: 0,
                    });
                    self.cur_mut().emit(Instr::ArrayPush {
                        arr: rest_reg,
                        val: item_reg,
                    });
                    self.cur_mut().emit(Instr::Jump { target: rest_loop });
                    let rest_end = self.cur().current_pc();
                    self.cur_mut().patch_jump(exit_rest, rest_end);
                    self.cur_mut().patch_jump(exit_rest2, rest_end);
                    if let Some(target_ref) = member_ref {
                        self.emit_member_target_store(target_ref, rest_reg)?;
                    } else {
                        self.bind_pattern_with_kind(
                            target,
                            rest_reg,
                            is_global_top,
                            declare,
                            is_var,
                            is_const,
                        )?;
                    }
                    let end_pc = self.cur().current_pc();
                    protected.push((protected_start, end_pc));
                } else {
                    // The close of a completed pattern is not protected: an error from
                    // `return` propagates, and it must not close the iterator again.
                    let end_pc = self.cur().current_pc();
                    protected.push((protected_start, end_pc));
                    let skip_close = self.cur_mut().emit(Instr::JumpIfTrue {
                        cond: done_reg,
                        target: 0,
                    });
                    self.cur_mut().emit(Instr::IterClose { iter: iter_reg });
                    let close_end = self.cur().current_pc();
                    self.cur_mut().patch_jump(skip_close, close_end);
                }
                protected.retain(|&(start, end)| start < end);
                if !protected.is_empty() {
                    self.emit_array_pattern_close_handler(&protected, iter_reg, done_reg, item_reg);
                }
                if !declare {
                    self.cur_mut().next_reg = save_outer;
                }
                Ok(())
            }
            BindingPatternData::ObjectPattern(obj_pat) => {
                // RequireObjectCoercible(value).
                let coercible = self.cur_mut().emit(Instr::JumpIfNotNullish {
                    val: val_reg,
                    target: 0,
                });
                let msg = self.intern_str("Cannot destructure 'undefined' or 'null'.");
                self.cur_mut().emit(Instr::ThrowTypeError { msg });
                let after_check = self.cur().current_pc();
                self.cur_mut().patch_jump(coercible, after_check);
                let save_outer = self.cur().next_reg;
                let rest = obj_pat.rest(self.ast);
                // With a rest element, collect the property keys that the pattern reads so
                // that the rest object excludes them.
                let excluded_reg = if rest.is_some() {
                    let reg = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::NewArray {
                        dst: reg,
                        start: 0,
                        count: 0,
                    });
                    Some(reg)
                } else {
                    None
                };
                for id in obj_pat.properties(self.ast).iter() {
                    let prop = self.ast.get_node_in_sub_range(id);
                    let save = self.cur().next_reg;
                    let item_reg = self.cur_mut().alloc_reg();
                    // ECMA-262 KeyedDestructuringAssignmentEvaluation evaluates a member target
                    // reference after the property name and before it reads the property.
                    let member_elem = if declare {
                        None
                    } else {
                        self.member_destructuring_element(prop.value(self.ast))
                    };
                    let static_key = if prop.computed(self.ast) {
                        None
                    } else {
                        self.static_property_key_name(prop.key(self.ast))
                    };
                    if let Some(key_str) = static_key {
                        let key_id = self.intern_cow(key_str);
                        if let Some(excluded) = excluded_reg {
                            let key_reg = self.cur_mut().alloc_reg();
                            let cid = self.add_const(ConstValue::Str(key_id));
                            self.cur_mut().emit(Instr::LoadConst {
                                dst: key_reg,
                                idx: cid,
                            });
                            self.cur_mut().emit(Instr::ArrayPush {
                                arr: excluded,
                                val: key_reg,
                            });
                        }
                        let member_ref = match member_elem {
                            Some((mem, init)) => {
                                Some((self.compile_member_target_reference(mem)?, init))
                            }
                            None => None,
                        };
                        let ic = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(Instr::GetProp {
                            dst: item_reg,
                            obj: val_reg,
                            key: key_id,
                            ic,
                        });
                        if let Some((target, init)) = member_ref {
                            self.emit_member_element_store(target, init, item_reg)?;
                            self.cur_mut().next_reg = save;
                            continue;
                        }
                    } else {
                        let key_reg = self.cur_mut().alloc_reg();
                        self.compile_property_key_expr(prop.key(self.ast), key_reg)?;
                        // The property name is converted before the member target is
                        // evaluated. Convert the key once also with a rest element, so the
                        // rest object excludes the same key that the property read used.
                        if excluded_reg.is_some() || member_elem.is_some() {
                            self.cur_mut().emit(Instr::ToPropKey {
                                dst: key_reg,
                                src: key_reg,
                            });
                        }
                        if let Some(excluded) = excluded_reg {
                            self.cur_mut().emit(Instr::ArrayPush {
                                arr: excluded,
                                val: key_reg,
                            });
                        }
                        let member_ref = match member_elem {
                            Some((mem, init)) => {
                                Some((self.compile_member_target_reference(mem)?, init))
                            }
                            None => None,
                        };
                        self.cur_mut().emit(Instr::GetElem {
                            dst: item_reg,
                            obj: val_reg,
                            key: key_reg,
                        });
                        if let Some((target, init)) = member_ref {
                            self.emit_member_element_store(target, init, item_reg)?;
                            self.cur_mut().next_reg = save;
                            continue;
                        }
                    }
                    self.bind_pattern_with_kind(
                        prop.value(self.ast),
                        item_reg,
                        is_global_top,
                        declare,
                        is_var,
                        is_const,
                    )?;
                    // Registers that the nested pattern allocated for new local bindings
                    // must stay reserved.
                    if !declare {
                        self.cur_mut().next_reg = save;
                    }
                }
                if let (Some(rest), Some(excluded)) = (rest, excluded_reg) {
                    let target = rest.argument(self.ast);
                    // ECMA-262 RestDestructuringAssignmentEvaluation evaluates a member
                    // target reference before it copies the properties.
                    let member_target = if declare {
                        None
                    } else {
                        self.member_assignment_target(target)
                    };
                    if let Some(mem) = member_target {
                        let target_ref = self.compile_member_target_reference(mem)?;
                        let rest_reg = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::ObjectRest {
                            dst: rest_reg,
                            src: val_reg,
                            excluded,
                        });
                        self.emit_member_target_store(target_ref, rest_reg)?;
                    } else {
                        let rest_reg = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::ObjectRest {
                            dst: rest_reg,
                            src: val_reg,
                            excluded,
                        });
                        self.bind_pattern_with_kind(
                            target,
                            rest_reg,
                            is_global_top,
                            declare,
                            is_var,
                            is_const,
                        )?;
                    }
                }
                if !declare {
                    self.cur_mut().next_reg = save_outer;
                }
                Ok(())
            }
            BindingPatternData::SimpleAssignmentTarget(target) => {
                self.store_simple_target(target, val_reg)
            }
            _ => Ok(()),
        }
    }

    fn compile_while(&mut self, w: WhileStatement<B>, label: Option<&'a str>) -> CompileResult {
        self.reset_completion();
        let loop_start = self.cur().current_pc();
        let scope_depth = self.cur().scope_depth;
        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
            scope_depth,
            label_only: false,
            iter_close: None,
        });

        let exit_jump = self.compile_jump_if_false(w.test(self.ast), 0)?;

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
        label: Option<&'a str>,
    ) -> CompileResult {
        self.reset_completion();
        let loop_start = self.cur().current_pc();
        let scope_depth = self.cur().scope_depth;
        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
            scope_depth,
            label_only: false,
            iter_close: None,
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

    fn compile_for(&mut self, f: ForStatement<B>, label: Option<&'a str>) -> CompileResult {
        self.reset_completion();
        self.enter_scope();
        let mut rebox_cells: Vec<u16> = Vec::new();
        if let Some(init) = f.init(self.ast) {
            match self.ast.for_statement_init_data(init) {
                ForStatementInitData::VariableDeclaration(vd) => {
                    let is_let = vd.kind(self.ast) == VariableKind::Let;
                    let locals_before = self.cur().locals.len();
                    if !self.is_fast() {
                        self.predeclare_tdz_var_decl(vd, None, false);
                    }
                    self.compile_var_decl(vd)?;
                    if is_let {
                        for b in &self.cur().locals[locals_before..] {
                            if let VarStorage::LocalCell(slot) = b.storage {
                                rebox_cells.push(slot);
                            }
                        }
                    }
                }
                ForStatementInitData::Expr(e) => {
                    let save = self.cur().next_reg;
                    let tmp = self.cur_mut().alloc_reg();
                    self.compile_expr_for_effect(e, tmp)?;
                    self.cur_mut().next_reg = save;
                }
            }
        }

        let test_pc = self.cur().current_pc();
        let exit_jump = if let Some(test) = f.test(self.ast) {
            Some(self.compile_jump_if_false(test, 0)?)
        } else {
            None
        };

        let scope_depth = self.cur().scope_depth;
        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
            scope_depth,
            label_only: false,
            iter_close: None,
        });

        self.compile_stmt(f.body(self.ast))?;

        let update_pc = self.cur().current_pc();
        for slot in rebox_cells {
            self.cur_mut().emit(Instr::ReboxLocalCell { slot });
        }
        if let Some(update) = f.update(self.ast) {
            let save = self.cur().next_reg;
            let tmp = self.cur_mut().alloc_reg();
            self.compile_expr_for_effect(update, tmp)?;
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

    fn compile_for_of(&mut self, fof: ForOfStatement<B>, label: Option<&'a str>) -> CompileResult {
        self.reset_completion();
        let is_await = fof.r#await(self.ast);
        let outer_scope_depth = self.cur().scope_depth;
        self.enter_scope();
        let src_reg = self.cur_mut().alloc_reg();
        let iter_reg = self.cur_mut().alloc_reg();
        let item_reg = self.cur_mut().alloc_reg();
        let done_reg = self.cur_mut().alloc_reg();

        let head_end = self.ast.span(fof.right(self.ast).node_id()).end;
        self.compile_for_head_expr(fof.left(self.ast), fof.right(self.ast), head_end, src_reg)?;
        self.cur_mut().emit(Instr::GetIterator {
            dst: iter_reg,
            src: src_reg,
            is_async: is_await,
        });

        let next_method_reg = if is_await {
            let reg = self.cur_mut().alloc_reg();
            let next_key = self.intern_str("next");
            let ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::GetProp {
                dst: reg,
                obj: iter_reg,
                key: next_key,
                ic,
            });
            Some(reg)
        } else {
            None
        };

        let test_pc = self.cur().current_pc();
        let exit_jump = if let Some(next_method_reg) = next_method_reg {
            let next_res_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::CallWithThis {
                dst: next_res_reg,
                callee: next_method_reg,
                this_reg: iter_reg,
                args_start: 0,
                argc: 0,
            });
            self.cur_mut().emit(Instr::Await {
                dst: next_res_reg,
                val: next_res_reg,
            });
            self.emit_require_object(next_res_reg, "Iterator result is not an object");
            let done_key = self.intern_str("done");
            let ic_done = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::GetProp {
                dst: done_reg,
                obj: next_res_reg,
                key: done_key,
                ic: ic_done,
            });
            let ej = self.cur_mut().emit(Instr::JumpIfTrue {
                cond: done_reg,
                target: 0,
            });
            let val_key = self.intern_str("value");
            let ic_val = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::GetProp {
                dst: item_reg,
                obj: next_res_reg,
                key: val_key,
                ic: ic_val,
            });
            ej
        } else {
            self.cur_mut().emit(Instr::IterStep {
                dst_val: item_reg,
                dst_done: done_reg,
                iter: iter_reg,
            });
            self.cur_mut().emit(Instr::JumpIfTrue {
                cond: done_reg,
                target: 0,
            })
        };

        let body_try_start = self.cur().current_pc();
        let gen_unwind_pushed = self.cur().is_generator;
        if gen_unwind_pushed {
            let ret_reg = self.cur_mut().alloc_reg();
            self.cur_mut()
                .cold_mut()
                .return_unwind_stack
                .push(ReturnUnwindEntry {
                    ret_reg,
                    scope_depth: outer_scope_depth,
                    is_finally: false,
                    exit_jumps: Vec::new(),
                });
        }
        let try_depth = {
            let try_exclusions = &mut self.cur_mut().cold_mut().try_exclusions;
            let depth = try_exclusions.len();
            try_exclusions.push(Vec::new());
            depth
        };
        self.bind_for_left_per_iteration(fof.left(self.ast), item_reg, head_end)?;
        // The binding of a `using` head is a resource of its iteration.
        if let ForStatementLeftData::VariableDeclaration(vd) =
            self.ast.for_statement_left_data(fof.left(self.ast))
            && matches!(
                vd.kind(self.ast),
                VariableKind::Using | VariableKind::AwaitUsing
            )
        {
            self.register_using_resource(item_reg, vd.kind(self.ast) == VariableKind::AwaitUsing);
        }

        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
            scope_depth: outer_scope_depth,
            label_only: false,
            iter_close: Some(LoopIterClose {
                iter: iter_reg,
                is_async: is_await,
                try_depth,
                scope_depth: outer_scope_depth,
            }),
        });
        self.compile_stmt(fof.body(self.ast))?;
        // The resource of the iteration is disposed inside the range of the body handler, so
        // that an error from its disposal closes the iterator.
        self.emit_using_scope_exit(outer_scope_depth + 1);
        let body_try_end = self.cur().current_pc();
        let body_exclusions = self.cur_mut().cold_mut().try_exclusions.pop().unwrap();

        let gen_unwind = if gen_unwind_pushed {
            self.cur_mut().cold_mut().return_unwind_stack.pop()
        } else {
            None
        };

        let update_pc = self.cur().current_pc();
        self.cur_mut().emit(Instr::Jump { target: test_pc });

        // Close the iterator if the loop body throws an uncaught exception.
        let err_reg = self.cur_mut().alloc_reg();
        let catch_pc = self.cur().current_pc();
        self.cur_mut().push_handlers_excluding(
            body_try_start,
            body_try_end,
            catch_pc,
            err_reg,
            &body_exclusions,
        );
        if is_await {
            // `AsyncIteratorClose` with a throw completion: errors from getting, calling,
            // or awaiting `return` are ignored in favor of the original exception.
            let method_reg = self.cur_mut().alloc_reg();
            let ignored_reg = self.cur_mut().alloc_reg();
            let close_start = self.cur().current_pc();
            let return_key = self.intern_str("return");
            let ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::GetProp {
                dst: method_reg,
                obj: iter_reg,
                key: return_key,
                ic,
            });
            let skip = self.cur_mut().emit(Instr::JumpIfNullish {
                val: method_reg,
                target: 0,
            });
            self.cur_mut().emit(Instr::CallWithThis {
                dst: ignored_reg,
                callee: method_reg,
                this_reg: iter_reg,
                args_start: 0,
                argc: 0,
            });
            self.cur_mut().emit(Instr::Await {
                dst: ignored_reg,
                val: ignored_reg,
            });
            let close_end = self.cur().current_pc();
            self.cur_mut().patch_jump(skip, close_end);
            self.cur_mut().handlers.push(ExceptionHandler {
                try_start: close_start,
                try_end: close_end,
                catch_pc: close_end,
                catch_reg: ignored_reg,
            });
        } else {
            // `IteratorClose` with a throw completion: errors from getting or calling
            // `return` are ignored in favor of the original exception.
            let ignored_reg = self.cur_mut().alloc_reg();
            let close_start = self.cur().current_pc();
            self.cur_mut().emit(Instr::IterClose { iter: iter_reg });
            let close_end = self.cur().current_pc();
            self.cur_mut().handlers.push(ExceptionHandler {
                try_start: close_start,
                try_end: close_end,
                catch_pc: close_end,
                catch_reg: ignored_reg,
            });
        }
        self.cur_mut().emit(Instr::Throw { val: err_reg });

        if let Some(unwind) = gen_unwind {
            let ret_pc = self.cur().current_pc();
            for jp in unwind.exit_jumps {
                self.cur_mut().patch_jump(jp, ret_pc);
            }
            self.cur_mut().return_handlers.push(ReturnHandler {
                try_start: body_try_start,
                try_end: body_try_end,
                handler_pc: ret_pc,
                ret_reg: unwind.ret_reg,
            });
            if is_await {
                self.emit_async_iterator_close(iter_reg);
            } else {
                self.cur_mut().emit(Instr::IterClose { iter: iter_reg });
            }
            self.emit_generator_return_exit(unwind.ret_reg);
        }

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

    fn compile_for_in(&mut self, fin: ForInStatement<B>, label: Option<&'a str>) -> CompileResult {
        self.reset_completion();
        self.enter_scope();
        let obj_reg = self.cur_mut().alloc_reg();
        let keys_reg = self.cur_mut().alloc_reg();
        let idx_reg = self.cur_mut().alloc_reg();
        let len_reg = self.cur_mut().alloc_reg();
        let item_reg = self.cur_mut().alloc_reg();
        let has_reg = self.cur_mut().alloc_reg();

        // Annex B.3.5: `for (var x = init in obj)` assigns `init` before `obj` is evaluated.
        let left = fin.left(self.ast);
        if let ForStatementLeftData::VariableDeclaration(vd) =
            self.ast.for_statement_left_data(left)
            && let Some(first) = vd.declarators(self.ast).iter().next()
            && let decl = self.ast.get_node_in_sub_range(first)
            && let Some(init) = decl.init(self.ast)
        {
            let fn_name = self.binding_target_fn_name(decl.id(self.ast));
            self.compile_named_expr_into(init, item_reg, fn_name)?;
            self.bind_for_left(left, item_reg)?;
        }

        let head_end = self.ast.span(fin.right(self.ast).node_id()).end;
        self.compile_for_head_expr(left, fin.right(self.ast), head_end, obj_reg)?;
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
        // Skip a key whose property the loop body deleted before the loop reached it.
        self.cur_mut().emit(Instr::ForInHas {
            state: has_reg,
            obj: obj_reg,
            key: item_reg,
            idx: idx_reg,
        });
        let skip_jump = self.cur_mut().emit(Instr::JumpIfFalse {
            cond: has_reg,
            target: 0,
        });

        self.bind_for_left_per_iteration(fin.left(self.ast), item_reg, head_end)?;

        let scope_depth = self.cur().scope_depth;
        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: false,
            scope_depth,
            label_only: false,
            iter_close: None,
        });
        self.compile_stmt(fin.body(self.ast))?;

        let update_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(skip_jump, update_pc);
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

    /// Compiles the expression `right` of a `for-in` or `for-of` loop into `dst`. When `left`
    /// is a lexical declaration, `right` runs in a scope where the bindings of `left` exist
    /// in their temporal dead zone, and the loop head ends at `head_end`.
    fn compile_for_head_expr(
        &mut self,
        left: ForStatementLeft<B>,
        right: Expr<B>,
        head_end: u32,
        dst: u16,
    ) -> CompileResult {
        let ForStatementLeftData::VariableDeclaration(vd) = self.ast.for_statement_left_data(left)
        else {
            return self.compile_expr_into(right, dst);
        };
        if self.is_fast() || vd.kind(self.ast) == VariableKind::Var {
            return self.compile_expr_into(right, dst);
        }
        let save = self.cur().next_reg;
        self.enter_scope();
        self.predeclare_tdz_var_decl(vd, Some(head_end), false);
        self.compile_expr_into(right, dst)?;
        self.leave_scope();
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Binds the head of a `for-in` or `for-of` loop for one iteration. A lexical
    /// declaration gets new bindings in each iteration, so that closures created in
    /// the loop body capture the value of their own iteration. The loop head ends at
    /// `head_end`.
    fn bind_for_left_per_iteration(
        &mut self,
        left: ForStatementLeft<B>,
        val_reg: u16,
        head_end: u32,
    ) -> CompileResult {
        let saved = std::mem::replace(&mut self.cur_mut().in_loop_head, true);
        if !self.is_fast()
            && let ForStatementLeftData::VariableDeclaration(vd) =
                self.ast.for_statement_left_data(left)
        {
            self.predeclare_tdz_var_decl(vd, Some(head_end), false);
        }
        let res = self.bind_for_left(left, val_reg);
        self.cur_mut().in_loop_head = saved;
        res
    }

    fn bind_for_left(&mut self, left: ForStatementLeft<B>, val_reg: u16) -> CompileResult {
        match self.ast.for_statement_left_data(left) {
            ForStatementLeftData::VariableDeclaration(vd) => {
                if let Some(first) = vd.declarators(self.ast).iter().next() {
                    let decl = self.ast.get_node_in_sub_range(first);
                    self.bind_pattern_with_kind(
                        decl.id(self.ast),
                        val_reg,
                        false,
                        true,
                        vd.kind(self.ast) == VariableKind::Var,
                        matches!(
                            vd.kind(self.ast),
                            VariableKind::Const | VariableKind::Using | VariableKind::AwaitUsing
                        ),
                    )?;
                }
                Ok(())
            }
            ForStatementLeftData::AssignmentTarget(target) => {
                self.store_assignment_target(target, val_reg)
            }
        }
    }

    fn compile_switch(&mut self, sw: SwitchStatement<B>, label: Option<&'a str>) -> CompileResult {
        self.reset_completion();
        let save = self.cur().next_reg;
        let disc_reg = self.cur_mut().alloc_reg();
        self.compile_expr_into(sw.discriminant(self.ast), disc_reg)?;

        let cases = sw.cases(self.ast);

        // The case block is one block scope for every clause.
        self.enter_scope();
        for id in cases.iter() {
            let case = self.ast.get_node_in_sub_range(id);
            self.predeclare_tdz_stmts(case.consequent(self.ast), true);
        }
        let mut pending = 0;
        for id in cases.iter() {
            let case = self.ast.get_node_in_sub_range(id);
            for cid in case.consequent(self.ast).iter() {
                let s = self.ast.get_node_in_sub_range(cid);
                pending += usize::from(self.declare_block_function(s)?);
            }
        }
        for id in cases.iter() {
            let case = self.ast.get_node_in_sub_range(id);
            for cid in case.consequent(self.ast).iter() {
                let s = self.ast.get_node_in_sub_range(cid);
                self.instantiate_block_stmt(s, &mut pending)?;
            }
        }
        let tests_base = self.cur().next_reg;

        let mut case_jumps: Vec<(usize, usize)> = Vec::new();
        let mut default_idx: Option<usize> = None;

        for (i, id) in cases.iter().enumerate() {
            let case = self.ast.get_node_in_sub_range(id);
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
                self.cur_mut().next_reg = tests_base;
            } else {
                default_idx = Some(i);
            }
        }
        let default_jump = self.cur_mut().emit(Instr::Jump { target: 0 });

        let scope_depth = self.cur().scope_depth - 1;
        self.cur_mut().loops.push(LoopContext {
            label,
            break_jumps: Vec::new(),
            continue_jumps: Vec::new(),
            is_switch: true,
            scope_depth,
            label_only: false,
            iter_close: None,
        });

        let mut case_pcs = vec![0u32; cases.len()];
        for (i, id) in cases.iter().enumerate() {
            let case = self.ast.get_node_in_sub_range(id);
            case_pcs[i] = self.cur().current_pc();
            for cid in case.consequent(self.ast).iter() {
                let s = self.ast.get_node_in_sub_range(cid);
                self.compile_stmt(s)?;
            }
        }
        self.leave_scope();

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

    fn compile_try(&mut self, try_stmt: TryStatement<B>) -> CompileResult {
        self.reset_completion();
        let handler = try_stmt.handler(self.ast);
        let finalizer = try_stmt.finalizer(self.ast);
        let fin_stmts: Option<SubRange<Stmt<B>>> = finalizer.map(|fin| fin.body(self.ast));

        let try_depth = {
            let try_exclusions = &mut self.cur_mut().cold_mut().try_exclusions;
            let depth = try_exclusions.len();
            try_exclusions.push(Vec::new());
            depth
        };

        if let Some(stmts) = fin_stmts {
            let loop_depth = self.cur().loops.len();
            let scope_depth = self.cur().scope_depth;
            self.cur_mut().cold_mut().finally_stack.push(FinallyEntry {
                stmts,
                loop_depth,
                try_depth,
                scope_depth,
            });
            if self.cur().is_generator {
                let ret_reg = self.cur_mut().alloc_reg();
                let scope_depth = self.cur().scope_depth;
                self.cur_mut()
                    .cold_mut()
                    .return_unwind_stack
                    .push(ReturnUnwindEntry {
                        ret_reg,
                        scope_depth,
                        is_finally: true,
                        exit_jumps: Vec::new(),
                    });
            }
        }

        let outer_try_start = self.cur().current_pc();
        let try_start = outer_try_start;
        self.compile_block_body(try_stmt.block(self.ast).body(self.ast))?;
        let try_end = self.cur().current_pc();

        if let Some(catch) = handler {
            let jump_after_catch = self.cur_mut().emit(Instr::Jump { target: 0 });
            let catch_pc = self.cur().current_pc();
            let catch_reg = self.cur_mut().alloc_reg();

            let catch_exclusions = self.cur().cold().unwrap().try_exclusions[try_depth].clone();
            self.cur_mut().push_handlers_excluding(
                try_start,
                try_end,
                catch_pc,
                catch_reg,
                &catch_exclusions,
            );

            // The completion value of the `try` block is discarded when the `catch` block runs.
            self.reset_completion();
            self.enter_scope();
            if let Some(param) = catch.param(self.ast) {
                // The bindings of the parameter exist before its initializers run, so
                // a reference in an initializer can use a binding that is not initialized.
                let init_end = self.ast.span(param.node_id()).end;
                let mut names = Vec::new();
                self.collect_pat_idents(param, &mut names);
                for var in names {
                    self.predeclare_tdz_binding(var, false, init_end, &[], false);
                }
                self.bind_pattern(param, catch_reg, false, true)?;
            }
            self.compile_block_body(catch.body(self.ast).body(self.ast))?;
            self.leave_scope();

            let after_catch = self.cur().current_pc();
            self.cur_mut().patch_jump(jump_after_catch, after_catch);
        }

        let outer_try_end = self.cur().current_pc();
        let exclusions = self.cur_mut().cold_mut().try_exclusions.pop().unwrap();

        if let Some(stmts) = fin_stmts {
            self.cur_mut().cold_mut().finally_stack.pop();
            let gen_unwind = if self.cur().is_generator {
                self.cur_mut().cold_mut().return_unwind_stack.pop()
            } else {
                None
            };

            // Normal completion path: execute finally, then jump past exception-rethrow finally.
            self.compile_finally_body(stmts)?;
            let jump_done = self.cur_mut().emit(Instr::Jump { target: 0 });

            // Abrupt exception path: catch any uncaught throw from try/catch, run finally, then rethrow.
            let exc_finally_pc = self.cur().current_pc();
            let exc_reg = self.cur_mut().alloc_reg();
            self.cur_mut().push_handlers_excluding(
                outer_try_start,
                outer_try_end,
                exc_finally_pc,
                exc_reg,
                &exclusions,
            );
            // On this path the `try` statement completes with the exception, or with the
            // abrupt completion of the `finally` block, whose value starts as `undefined`.
            self.reset_completion();
            self.compile_block_body(stmts)?;
            self.cur_mut().emit(Instr::Throw { val: exc_reg });

            if let Some(unwind) = gen_unwind {
                let ret_finally_pc = self.cur().current_pc();
                for jp in unwind.exit_jumps {
                    self.cur_mut().patch_jump(jp, ret_finally_pc);
                }
                self.cur_mut().return_handlers.push(ReturnHandler {
                    try_start: outer_try_start,
                    try_end: outer_try_end,
                    handler_pc: ret_finally_pc,
                    ret_reg: unwind.ret_reg,
                });
                self.compile_block_body(stmts)?;
                self.emit_generator_return_exit(unwind.ret_reg);
            }

            let done_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(jump_done, done_pc);
        }
        Ok(())
    }

    /// Compiles `func` into a function prototype.
    ///
    /// The prototype is named by the function's own binding identifier, else by
    /// `inferred_name` (ECMA-262 NamedEvaluation), else `""`.
    fn compile_function_into(
        &mut self,
        func: Function<B>,
        reserved_proto_id: Option<u32>,
        is_arrow: bool,
        inferred_name: Option<Cow<'a, str>>,
    ) -> CompileResult<u32> {
        if let SemanticData::Fast(fast) = &self.semantic {
            if func.r#async(self.ast) || func.generator(self.ast) {
                return Err(CompileFailure::Bail);
            }
            if reserved_proto_id.is_none() && func.id(self.ast).is_some() {
                return Err(CompileFailure::Bail);
            }
            if self.fn_stack.len() == 1 {
                if self.cur().scope_depth > 0 {
                    return Err(CompileFailure::Bail);
                }
            } else if !fast.in_capture_scanned_fn {
                return Err(CompileFailure::NeedCaptureScan);
            }
        }

        let proto_id = match reserved_proto_id {
            Some(id) => id,
            None => self.reserve_proto(),
        };

        let name_str = match func.id(self.ast) {
            Some(id) => self.intern_str(self.ast.get_utf8(id.name(self.ast))),
            None => self.intern_cow(inferred_name.unwrap_or(Cow::Borrowed(""))),
        };

        let params = func.params(self.ast);
        let is_generator = func.generator(self.ast);
        let is_async = func.r#async(self.ast);
        self.compile_callable_body(
            proto_id,
            name_str,
            params,
            func.body(self.ast),
            func.node_id().into_raw(),
            is_arrow,
            is_generator,
            is_async,
        )?;
        self.set_function_source(proto_id, self.ast.span(func.node_id()));
        Ok(proto_id)
    }

    /// Compiles `arrow` into a function prototype named `inferred_name`, or `""`.
    fn compile_arrow_into(
        &mut self,
        arrow: ArrowFunctionExpression<B>,
        inferred_name: Option<Cow<'a, str>>,
    ) -> CompileResult<u32> {
        if let SemanticData::Fast(fast) = &self.semantic {
            if arrow.r#async(self.ast) {
                return Err(CompileFailure::Bail);
            }
            if self.fn_stack.len() == 1 {
                if self.cur().scope_depth > 0 {
                    return Err(CompileFailure::Bail);
                }
            } else if !fast.in_capture_scanned_fn {
                return Err(CompileFailure::NeedCaptureScan);
            }
        }

        let proto_id = self.reserve_proto();
        let name_str = self.intern_cow(inferred_name.unwrap_or(Cow::Borrowed("")));
        let params = arrow.params(self.ast);
        let is_async = arrow.r#async(self.ast);
        match self.ast.arrow_function_body_data(arrow.body(self.ast)) {
            ArrowFunctionBodyData::FunctionBody(body) => {
                self.compile_callable_body(
                    proto_id,
                    name_str,
                    params,
                    body,
                    arrow.node_id().into_raw(),
                    true,
                    false,
                    is_async,
                )?;
            }
            ArrowFunctionBodyData::Expr(expr) => {
                self.compile_callable_body_expr(
                    proto_id,
                    name_str,
                    params,
                    expr,
                    arrow.node_id().into_raw(),
                    true,
                    is_async,
                )?;
            }
        }
        self.set_function_source(proto_id, self.ast.span(arrow.node_id()));
        Ok(proto_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_callable_body(
        &mut self,
        proto_id: u32,
        name_str: u32,
        params: FormalParameters<B>,
        body: FunctionBody<B>,
        fn_node: NodeId,
        is_arrow: bool,
        is_generator: bool,
        is_async: bool,
    ) -> CompileResult {
        let can_rewind = matches!(
            &self.semantic,
            SemanticData::Fast(fast) if fast.has_non_top_fns && !fast.in_capture_scanned_fn
        ) && self.fn_stack.len() == 1;

        if !can_rewind {
            return self.compile_callable_body_once(
                proto_id,
                name_str,
                params,
                body,
                fn_node,
                is_arrow,
                is_generator,
                is_async,
            );
        }

        let saved_functions_len = self.functions.len();
        let saved_template_sites_len = self.cold.as_deref().map_or(0, |c| c.template_sites.len());
        match self.compile_callable_body_once(
            proto_id,
            name_str,
            params,
            body,
            fn_node,
            is_arrow,
            is_generator,
            is_async,
        ) {
            Ok(()) => Ok(()),
            Err(CompileFailure::NeedCaptureScan) => {
                debug_assert_eq!(self.fn_stack.len(), 2);
                let _ = self.pop_builder();
                self.functions.truncate(saved_functions_len);
                if let Some(cold) = self.cold.as_deref_mut() {
                    cold.template_sites.truncate(saved_template_sites_len);
                }
                self.scan_fast_fn_captures(params, FastFnBody::Block(body))?;
                if let SemanticData::Fast(fast) = &mut self.semantic {
                    fast.in_capture_scanned_fn = true;
                }
                let res = self.compile_callable_body_once(
                    proto_id,
                    name_str,
                    params,
                    body,
                    fn_node,
                    is_arrow,
                    is_generator,
                    is_async,
                );
                if let SemanticData::Fast(fast) = &mut self.semantic {
                    fast.in_capture_scanned_fn = false;
                    fast.captured.clear();
                }
                res
            }
            Err(e) => Err(e),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_callable_body_once(
        &mut self,
        proto_id: u32,
        name_str: u32,
        params: FormalParameters<B>,
        body: FunctionBody<B>,
        fn_node: NodeId,
        is_arrow: bool,
        is_generator: bool,
        is_async: bool,
    ) -> CompileResult {
        let items = params.items(self.ast);
        let rest = params.rest(self.ast);
        let arity = items.len() as u16;
        let has_rest = rest.is_some();

        let strict = self.has_use_strict(body.directives(self.ast));
        let builder = self.push_builder(name_str, arity, has_rest, is_arrow, false);
        builder.is_generator = is_generator;
        builder.is_async = is_async;
        builder.strict |= strict;
        if !is_arrow
            && let Some(fn_var) = self
                .cold
                .as_deref_mut()
                .and_then(|c| c.pending_derived_ctor.take())
        {
            self.begin_derived_ctor(fn_var);
        }
        self.capture_derived_ctor_this();
        let outer_withs = self.active_withs;
        let has_eval_vars = self.declare_eval_var_object(fn_node);
        // ECMA-262 FunctionDeclarationInstantiation step 22: a non-strict function with a
        // simple parameter list has a mapped arguments object.
        let mapped_arguments =
            !is_arrow && !self.cur().strict && !has_rest && self.has_simple_params(items);
        // A parameter named `arguments` replaces the arguments object, and a `var arguments`
        // of the body starts with the value of that parameter (ECMA-262
        // FunctionDeclarationInstantiation step 22).
        let arguments_use = if is_arrow || self.has_param_named(items, rest, "arguments") {
            None
        } else {
            self.arguments_use(fn_node)
        };
        if mapped_arguments {
            self.cur_mut().mapped_arguments = true;
            self.cur_mut().param_cells_for_arguments = arguments_use.is_some();
        }
        let arguments_cell = arguments_use.is_some_and(|u| u.in_arrow || u.assigned);
        if arguments_cell {
            // An arrow function uses the arguments object of its enclosing function, and
            // an assignment to `arguments` replaces the binding, so the function keeps the
            // object in a local cell named `arguments`, which the arrow function captures.
            // The parameters can contain such an arrow function.
            let storage = self
                .cur_mut()
                .declare_local(Cow::Borrowed("arguments"), true);
            self.emit_load_arguments_into(storage);
        }

        self.bind_formal_params_with_eval_vars(has_eval_vars, items, rest)?;

        // With parameter expressions, the declarations of the body are in a separate
        // environment (ECMA-262 FunctionDeclarationInstantiation step 28). If the body
        // declares `arguments`, hide the binding of the parameters, so that the body
        // declarations create their own binding.
        let hide_arguments = arguments_cell
            && (has_rest || !self.has_simple_params(items))
            && self.body_declares_arguments(body.body(self.ast));
        if hide_arguments
            && let Some(binding) = self
                .cur_mut()
                .locals
                .iter_mut()
                .rev()
                .find(|b| b.name == "arguments")
        {
            binding.name = Cow::Borrowed("%arguments");
        }

        if is_generator {
            // A generator call binds its parameters before it creates the generator object
            // (EvaluateGeneratorBody and EvaluateAsyncGeneratorBody). This first `Yield`
            // marks the end of that binding: the VM runs the function up to it at call time
            // and leaves the generator in the suspended-start state there. The parameter
            // list cannot contain `yield`, so this is always the first `Yield` of the code.
            let marker = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::Yield {
                dst: marker,
                val: marker,
            });
            self.cur_mut().next_reg = marker;
        }

        let stmts = body.body(self.ast);

        if self.has_param_expressions(items, rest) && !self.is_fast() {
            self.separate_body_bindings(stmts);
        }
        self.hoist_var_declarations(stmts);
        if (hide_arguments || arguments_use.is_some_and(|u| u.body_var))
            && let Some(storage) = self.cur().lookup_local("arguments")
        {
            // A `var arguments` binding of the body starts with the arguments object.
            self.emit_load_arguments_into(storage);
        }

        let mut last_stmt_terminates = false;
        if self.is_fast() {
            // Fast path forbids nested function declarations; compile_decl bails if one appears.
            for id in stmts.iter() {
                let stmt = self.ast.get_node_in_sub_range(id);
                last_stmt_terminates = matches!(
                    self.ast.stmt_data(stmt),
                    StmtData::ReturnStatement(_) | StmtData::ThrowStatement(_)
                );
                self.compile_stmt(stmt)?;
            }
        } else {
            self.predeclare_tdz_stmts(stmts, false);
            // Hoist inner function declarations
            let mut hoisted = Vec::new();
            for id in stmts.iter() {
                let stmt = self.ast.get_node_in_sub_range(id);
                if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
                    && let DeclData::Function(f) = self.ast.decl_data(decl)
                    && let Some(id) = f.id(self.ast)
                {
                    let fname = self.ast.get_utf8(id.name(self.ast));
                    let captured = self.is_captured(id.node_id().into_raw());
                    let storage = self.cur_mut().declare_local(Cow::Borrowed(fname), captured);
                    let inner_id = self.reserve_proto();
                    hoisted.push((f, inner_id, storage));
                }
            }
            // Compile each function after binding the lexical names declared before it, so its
            // body resolves them to this function's bindings (see `instantiate_block_stmt`).
            let mut hoisted = hoisted.into_iter();
            let mut pending = hoisted.len();
            for id in stmts.iter() {
                if pending == 0 {
                    break;
                }
                let stmt = self.ast.get_node_in_sub_range(id);
                if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
                    && let DeclData::Function(f) = self.ast.decl_data(decl)
                    && f.id(self.ast).is_some()
                {
                    let (f, inner_id, storage) = hoisted.next().expect("hoisted function");
                    pending -= 1;
                    self.compile_function_into(f, Some(inner_id), false, None)?;
                    let tmp = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::MakeClosure {
                        dst: tmp,
                        proto_id: inner_id,
                    });
                    self.emit_store_storage(storage, tmp);
                    self.cur_mut().next_reg = tmp;
                } else {
                    self.predeclare_lexical_stmt(stmt);
                }
            }

            for id in stmts.iter() {
                let stmt = self.ast.get_node_in_sub_range(id);
                if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
                    && matches!(self.ast.decl_data(decl), DeclData::Function(_))
                {
                    continue;
                }
                last_stmt_terminates = matches!(
                    self.ast.stmt_data(stmt),
                    StmtData::ReturnStatement(_) | StmtData::ThrowStatement(_)
                );
                self.compile_stmt(stmt)?;
                if self.cur().derived_ctor && self.is_super_call_stmt(stmt) {
                    // Each later statement runs after this `super()` call bound `this`.
                    self.cur_mut().this_initialized = true;
                }
            }
        }

        let has_using_scope = self
            .cur()
            .cold()
            .and_then(|c| c.using_scopes.last())
            .is_some_and(|scope| scope.depth == 0);
        self.emit_using_scope_exit(0);
        if has_using_scope
            || !last_stmt_terminates
            || !matches!(
                self.cur().code.last(),
                Some(Instr::Return { .. } | Instr::Throw { .. })
            )
        {
            let undef = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::LoadUndef { dst: undef });
            self.cur_mut().emit(Instr::Return { val: undef });
        }

        // The fast path has no semantic model to find out before the parameters are bound
        // whether the function references `arguments`, so its parameters are not in cells.
        if self.is_fast() && mapped_arguments && arity > 0 && self.cur().uses_arguments {
            return Err(CompileFailure::Bail);
        }

        self.cur_mut().finish_this_binding();
        if has_eval_vars {
            self.active_withs = outer_withs;
        }
        let proto = self.pop_builder();
        self.functions[proto_id as usize] = proto;
        Ok(())
    }

    /// Whether the function with the node `fn_node` contains a direct eval call that is not
    /// strict mode code and whose variable environment is the function: a call outside
    /// nested functions.
    fn has_sloppy_direct_eval(&mut self, fn_node: NodeId) -> bool {
        let (semantic, raw_ast) = match &self.semantic {
            SemanticData::Full {
                semantic, raw_ast, ..
            } => (*semantic, *raw_ast),
            SemanticData::Fast(_) => return false,
        };
        let Some(scope) = semantic.scope_of(fn_node) else {
            return false;
        };
        let scopes = self.cold_mut().eval_var_fn_scopes.get_or_insert_with(|| {
            let mut scopes = FxHashSet::default();
            for entry in semantic.iter_references() {
                let reference = entry.reference;
                if raw_ast.get_utf8(reference.name) != "eval"
                    || semantic.scope(reference.scope).flags.strict
                {
                    continue;
                }
                let mut cur = Some(reference.scope);
                while let Some(id) = cur {
                    let s = semantic.scope(id);
                    if s.kind == ScopeKind::Function {
                        scopes.insert(id.index());
                        break;
                    }
                    cur = s.parent;
                }
            }
            scopes
        });
        scopes.contains(&scope.index())
    }

    /// Creates the object for the `var` and function declarations of direct eval code in the
    /// function that the current builder compiles, when the function can contain such a call.
    ///
    /// The object has no prototype. It is a hidden local binding and acts as an object
    /// environment between the function and its outer environments: the references that the
    /// function and its eval code do not resolve to a local binding look it up first, like
    /// the binding object of a `with` statement. Returns whether it created the object. The
    /// caller then ends the environment with `active_withs -= 1`.
    fn declare_eval_var_object(&mut self, fn_node: NodeId) -> bool {
        if !self.has_sloppy_direct_eval(fn_node) {
            return false;
        }
        self.push_eval_var_object();
        true
    }

    /// Creates a variable object for the current function and makes it the innermost
    /// environment that eval code declares its `var` and function declarations in.
    fn push_eval_var_object(&mut self) {
        let binding = format!("%evalvars{}", self.next_synth_id);
        self.next_synth_id += 1;
        let storage =
            self.cur_mut()
                .declare_binding(Cow::Owned(binding.clone()), true, BindingKind::Const);
        let depth = self.cur().scope_depth;
        let save = self.cur().next_reg;
        let obj = self.cur_mut().alloc_reg();
        let proto = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::NewObject { dst: obj, cap: 0 });
        self.cur_mut().emit(Instr::LoadNull { dst: proto });
        self.cur_mut().emit(Instr::SetProto { obj, proto });
        self.emit_store_storage(storage, obj);
        self.cur_mut().next_reg = save;
        let cold = self.cur_mut().cold_mut();
        cold.with_scopes.push(WithScope {
            depth,
            binding: binding.clone(),
            implicit: true,
        });
        cold.eval_vars = Some(binding);
        self.active_withs += 1;
    }

    /// Stores the arguments object of the current function in `storage`.
    fn emit_load_arguments_into(&mut self, storage: VarStorage) {
        let save = self.cur().next_reg;
        let tmp = self.cur_mut().alloc_reg();
        self.cur_mut().uses_arguments = true;
        self.cur_mut().emit(Instr::LoadArguments { dst: tmp });
        self.emit_store_storage(storage, tmp);
        self.cur_mut().next_reg = save;
    }

    /// Whether the function body `stmts` declares a `var` or a function named `arguments`.
    fn body_declares_arguments(&self, stmts: SubRange<Stmt<B>>) -> bool {
        let mut vars = Vec::new();
        self.collect_hoisted_vars(stmts, &mut vars);
        vars.iter().any(|var| var.name == "arguments")
            || stmts.iter().any(|id| {
                let stmt = self.ast.get_node_in_sub_range(id);
                matches!(
                    self.ast.stmt_data(stmt),
                    StmtData::Declaration(decl)
                        if matches!(
                            self.ast.decl_data(decl),
                            DeclData::Function(f)
                                if f.id(self.ast).is_some_and(|id| {
                                    self.ast.get_utf8(id.name(self.ast)) == "arguments"
                                })
                        )
                )
            })
    }

    /// Whether the formal parameters `items` are a simple parameter list: binding
    /// identifiers without initializers (ECMA-262 IsSimpleParameterList). The rest
    /// parameter is not in `items`.
    fn has_simple_params(&self, items: SubRange<FormalParameterItem<B>>) -> bool {
        items.iter().all(|id| {
            let item = self.ast.get_node_in_sub_range(id);
            matches!(
                self.ast.formal_parameter_item_data(item),
                FormalParameterItemData::FormalParameter(fp)
                    if fp.initializer(self.ast).is_none()
                        && matches!(
                            self.ast.formal_parameter_pattern_data(fp.pattern(self.ast)),
                            FormalParameterPatternData::BindingIdentifier(_)
                        )
            )
        })
    }

    /// Returns how the code of the non-arrow function `fn_node` references the implicit
    /// `arguments` object of the function, or `None` if it does not. Always `None` on the
    /// fast path.
    fn arguments_use(&mut self, fn_node: NodeId) -> Option<ArgumentsUse> {
        let (semantic, raw_ast) = match &self.semantic {
            SemanticData::Full {
                semantic, raw_ast, ..
            } => (*semantic, *raw_ast),
            SemanticData::Fast(_) => return None,
        };
        let scope = semantic.scope_of(fn_node)?.index();
        let scopes = self.cold_mut().arguments_fn_scopes.get_or_insert_with(|| {
            let mut scopes: FxHashMap<usize, ArgumentsUse> = FxHashMap::default();
            for entry in semantic.iter_references() {
                let reference = entry.reference;
                // Code of a direct eval call can reference `arguments`, so the binding must
                // exist for it like for a reference in an arrow function.
                let name = raw_ast.get_utf8(reference.name);
                let is_eval = name == "eval";
                if !is_eval && name != "arguments" {
                    continue;
                }
                // A reference that resolves to a `var arguments` of a function body uses the
                // arguments object only as the initial value of that variable.
                let (start, body_var) = match reference.symbol {
                    _ if is_eval => (reference.scope, false),
                    None => (reference.scope, false),
                    Some(symbol) if semantic.symbol(symbol).flags.is_hoisting_var() => {
                        (semantic.scope_of_symbol(symbol), true)
                    }
                    Some(_) => continue,
                };
                // Find the nearest function that has an arguments object. The functions
                // between the reference and it are arrow functions.
                let mut cur = start;
                let mut in_arrow = false;
                loop {
                    let s = semantic.scope(cur);
                    if s.flags.arguments_barrier {
                        // The `var arguments` of an arrow function is its own variable.
                        if !(body_var && in_arrow) {
                            let entry = scopes.entry(cur.index()).or_default();
                            entry.in_arrow |= is_eval || (!body_var && in_arrow);
                            entry.assigned |= !is_eval && !body_var && reference.flags.is_write();
                            entry.body_var |= body_var;
                        }
                        break;
                    }
                    in_arrow |= s.kind == ScopeKind::Function;
                    let Some(parent) = s.parent else {
                        break;
                    };
                    cur = parent;
                }
            }
            scopes
        });
        scopes.get(&scope).copied()
    }

    fn utf16_literal(&mut self, units: impl Iterator<Item = u16>) -> ConstValue {
        use std::fmt::Write;
        let mut encoded = String::new();
        for unit in units {
            write!(encoded, "{unit:04x}").unwrap();
        }
        ConstValue::Utf16(self.intern_cow(Cow::Owned(encoded)))
    }

    /// Reconstructs the literal body from its byte span. A genuine U+FFFD
    /// in the same pattern has no entry in the list of surrogate positions.
    fn eval_pattern(&self, start: usize, pattern: &str) -> Option<Vec<u16>> {
        let positions = &self.cold.as_ref()?.eval_surrogates;
        let first = positions.partition_point(|&(pos, _)| pos < start);
        let end = positions.partition_point(|&(pos, _)| pos < start + pattern.len());
        if first == end {
            return None;
        }
        let mut units = Vec::new();
        let mut prev = 0;
        for &(pos, unit) in &positions[first..end] {
            let offset = pos - start;
            units.extend(pattern[prev..offset].encode_utf16());
            units.push(unit);
            prev = offset + char::REPLACEMENT_CHARACTER.len_utf8();
        }
        units.extend(pattern[prev..].encode_utf16());
        Some(units)
    }

    fn string_literal_const(&mut self, literal: StringLiteral<B>) -> u32 {
        let text = self.ast.get_wtf8(literal.value(self.ast));
        let literal = if let Some(utf8) = text.as_str() {
            ConstValue::Str(self.intern_str(utf8))
        } else {
            self.utf16_literal(text.to_ill_formed_utf16())
        };
        self.add_const(literal)
    }

    /// Stores the value of the last directive of a script in `comp_reg`. A directive is an
    /// expression statement, so it gives the completion value of the script unless a later
    /// statement gives one.
    fn compile_directive_completion(&mut self, directives: SubRange<Directive<B>>, comp_reg: u16) {
        let skip = usize::from(self.added_strict_directive);
        let Some(id) = directives.iter().skip(skip).last() else {
            return;
        };
        let directive = self.ast.get_node_in_sub_range(id);
        let literal = directive.expression(self.ast);
        let idx = self.string_literal_const(literal);
        self.cur_mut().emit(Instr::LoadConst { dst: comp_reg, idx });
    }

    /// Sets the completion value to `undefined` before a statement whose completion value is
    /// `undefined` when its body gives no value (ECMA-262 UpdateEmpty(_, undefined)): `if`,
    /// loop, `switch`, and `try` statements. Only code with an observable completion value
    /// (scripts and eval code) has a completion register.
    fn reset_completion(&mut self) {
        if let Some(comp_reg) = self.cur().completion_reg {
            self.cur_mut().emit(Instr::LoadUndef { dst: comp_reg });
        }
    }

    /// Compiles the statements of a `finally` block. The completion value of the block is
    /// discarded when the block completes normally (ECMA-262 TryStatement evaluation), so
    /// the completion value from before the block is restored after it.
    fn compile_finally_body(&mut self, stmts: SubRange<Stmt<B>>) -> CompileResult {
        let Some(comp_reg) = self.cur().completion_reg else {
            return self.compile_block_body(stmts);
        };
        let save = self.cur().next_reg;
        let saved = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::Move {
            dst: saved,
            src: comp_reg,
        });
        self.cur_mut().emit(Instr::LoadUndef { dst: comp_reg });
        self.compile_block_body(stmts)?;
        self.cur_mut().emit(Instr::Move {
            dst: comp_reg,
            src: saved,
        });
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Returns whether `directives` contain a Use Strict Directive.
    fn has_use_strict(&self, directives: SubRange<Directive<B>>) -> bool {
        directives.iter().any(|id| {
            let directive = self.ast.get_node_in_sub_range(id);
            self.ast.get_utf8(directive.value(self.ast)) == "use strict"
        })
    }

    /// Binds the `var` names that `stmts` declares, also in nested blocks, `if` statements,
    /// and loops, in the current function and initializes them to `undefined`, so functions
    /// compiled before a declaration runs resolve the names to these bindings.
    fn hoist_var_declarations(&mut self, stmts: SubRange<Stmt<B>>) {
        if !self.has_any_var {
            return;
        }
        let mut hoisted_vars = Vec::new();
        self.collect_hoisted_vars(stmts, &mut hoisted_vars);
        for HoistedVar {
            name: vname,
            captured,
            ..
        } in hoisted_vars
        {
            // The bindings around the call of eval code are not in its variable environment.
            let base = if self.is_eval && self.cur().is_top_level {
                self.eval_level_base
            } else {
                0
            };
            let declared = self
                .cur()
                .lookup_local_with_depth(vname)
                .is_some_and(|(_, depth)| base == 0 || depth > base);
            if !declared {
                let storage = self.cur_mut().declare_local(Cow::Borrowed(vname), captured);
                if let VarStorage::LocalReg(r) = storage {
                    self.cur_mut().emit(Instr::LoadUndef { dst: r });
                }
            }
        }
    }

    /// Whether `stmts` declare a `let`, `const`, or `class` binding at their top level.
    fn has_top_level_lexical_decl(&self, stmts: SubRange<Stmt<B>>) -> bool {
        stmts.iter().any(|id| {
            let stmt = self.ast.get_node_in_sub_range(id);
            let StmtData::Declaration(decl) = self.ast.stmt_data(stmt) else {
                return false;
            };
            match self.ast.decl_data(decl) {
                DeclData::VariableDeclaration(vd) => vd.kind(self.ast) != VariableKind::Var,
                DeclData::Class(_) => true,
                _ => false,
            }
        })
    }

    /// Collects the top-level declarations of a script or eval code `stmts` whose top-level
    /// function declarations are named `fn_names`.
    fn global_declarations(
        &self,
        stmts: SubRange<Stmt<B>>,
        fn_names: &[&'a str],
    ) -> GlobalDeclarations {
        let mut decls = GlobalDeclarations {
            eval: self.is_eval,
            ..GlobalDeclarations::default()
        };
        // The lexical declarations of eval code are in its own lexical environment.
        let lexical_is_global = !self.is_eval;
        let mut seen: FxHashSet<&'a str> = FxHashSet::default();
        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            let StmtData::Declaration(decl) = self.ast.stmt_data(stmt) else {
                continue;
            };
            match self.ast.decl_data(decl) {
                DeclData::VariableDeclaration(vd) if vd.kind(self.ast) != VariableKind::Var => {
                    let is_const = vd.kind(self.ast) != VariableKind::Let;
                    let mut names = Vec::new();
                    self.collect_var_decl_idents(vd, &mut names);
                    for var in names {
                        if seen.insert(var.name) && lexical_is_global {
                            decls.lexical.push((var.name.to_owned(), is_const));
                        }
                    }
                }
                DeclData::Class(cls) => {
                    if let Some(id) = cls.id(self.ast) {
                        let name = self.ast.get_utf8(id.name(self.ast));
                        if seen.insert(name) && lexical_is_global {
                            decls.lexical.push((name.to_owned(), false));
                        }
                    }
                }
                _ => {}
            }
        }
        for &name in fn_names {
            if seen.insert(name) {
                decls.functions.push(name.to_owned());
            }
        }
        let mut hoisted_vars = Vec::new();
        self.collect_hoisted_vars(stmts, &mut hoisted_vars);
        for var in &hoisted_vars {
            if !var.annex_b && seen.insert(var.name) {
                decls.vars.push(var.name.to_owned());
            }
        }
        for var in &hoisted_vars {
            if var.annex_b && seen.insert(var.name) {
                decls.annex_b_functions.push(var.name.to_owned());
            }
        }
        decls
    }

    fn collect_hoisted_vars(&self, stmts: SubRange<Stmt<B>>, out: &mut Vec<HoistedVar<'a>>) {
        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            self.collect_hoisted_vars_stmt(stmt, out);
        }
    }

    fn collect_hoisted_vars_stmt(&self, stmt: Stmt<B>, out: &mut Vec<HoistedVar<'a>>) {
        match self.ast.stmt_data(stmt) {
            StmtData::Declaration(decl) => match self.ast.decl_data(decl) {
                DeclData::VariableDeclaration(vd) if vd.kind(self.ast) == VariableKind::Var => {
                    self.collect_var_decl_idents(vd, out);
                }
                DeclData::Function(f) => {
                    // Annex B.3.2: an eligible block-level function also binds its name in the
                    // enclosing var scope, initialized to `undefined`.
                    if let Some(id) = f.id(self.ast)
                        && let Some(companion) = self.annex_b_companion(id)
                    {
                        out.push(HoistedVar {
                            name: self.ast.get_utf8(id.name(self.ast)),
                            node: id.node_id().into_raw(),
                            captured: self.is_symbol_captured(companion),
                            annex_b: true,
                        });
                    }
                }
                _ => {}
            },
            StmtData::BlockStatement(b) => {
                self.collect_hoisted_vars(b.body(self.ast), out);
            }
            StmtData::IfStatement(ifs) => {
                self.collect_hoisted_vars_stmt(ifs.consequent(self.ast), out);
                if let Some(alt) = ifs.alternate(self.ast) {
                    self.collect_hoisted_vars_stmt(alt, out);
                }
            }
            StmtData::WhileStatement(w) => {
                self.collect_hoisted_vars_stmt(w.body(self.ast), out);
            }
            StmtData::DoWhileStatement(dw) => {
                self.collect_hoisted_vars_stmt(dw.body(self.ast), out);
            }
            StmtData::ForStatement(f) => {
                if let Some(init) = f.init(self.ast)
                    && let ForStatementInitData::VariableDeclaration(vd) =
                        self.ast.for_statement_init_data(init)
                    && vd.kind(self.ast) == VariableKind::Var
                {
                    self.collect_var_decl_idents(vd, out);
                }
                self.collect_hoisted_vars_stmt(f.body(self.ast), out);
            }
            StmtData::ForInStatement(f) => {
                self.collect_for_left_var_idents(f.left(self.ast), out);
                self.collect_hoisted_vars_stmt(f.body(self.ast), out);
            }
            StmtData::ForOfStatement(f) => {
                self.collect_for_left_var_idents(f.left(self.ast), out);
                self.collect_hoisted_vars_stmt(f.body(self.ast), out);
            }
            StmtData::SwitchStatement(sw) => {
                for id in sw.cases(self.ast).iter() {
                    let case = self.ast.get_node_in_sub_range(id);
                    self.collect_hoisted_vars(case.consequent(self.ast), out);
                }
            }
            StmtData::LabeledStatement(l) => {
                self.collect_hoisted_vars_stmt(l.body(self.ast), out);
            }
            StmtData::WithStatement(w) => {
                self.collect_hoisted_vars_stmt(w.body(self.ast), out);
            }
            StmtData::TryStatement(t) => {
                self.collect_hoisted_vars(t.block(self.ast).body(self.ast), out);
                if let Some(h) = t.handler(self.ast) {
                    self.collect_hoisted_vars(h.body(self.ast).body(self.ast), out);
                }
                if let Some(fin) = t.finalizer(self.ast) {
                    self.collect_hoisted_vars(fin.body(self.ast), out);
                }
            }
            _ => {}
        }
    }

    fn collect_var_decl_idents(&self, vd: VariableDeclaration<B>, out: &mut Vec<HoistedVar<'a>>) {
        for id in vd.declarators(self.ast).iter() {
            let d = self.ast.get_node_in_sub_range(id);
            self.collect_pat_idents(d.id(self.ast), out);
        }
    }

    fn collect_for_left_var_idents(
        &self,
        left: ForStatementLeft<B>,
        out: &mut Vec<HoistedVar<'a>>,
    ) {
        if let ForStatementLeftData::VariableDeclaration(vd) =
            self.ast.for_statement_left_data(left)
            && vd.kind(self.ast) == VariableKind::Var
        {
            self.collect_var_decl_idents(vd, out);
        }
    }

    fn collect_pat_idents(&self, pat: BindingPattern<B>, out: &mut Vec<HoistedVar<'a>>) {
        match self.ast.binding_pattern_data(pat) {
            BindingPatternData::BindingIdentifier(ident) => {
                out.push(HoistedVar {
                    name: self.ast.get_utf8(ident.name(self.ast)),
                    node: ident.node_id().into_raw(),
                    captured: self.is_captured(ident.node_id().into_raw()),
                    annex_b: false,
                });
            }
            BindingPatternData::AssignmentPattern(ap) => {
                self.collect_pat_idents(ap.left(self.ast), out);
            }
            BindingPatternData::BindingRestElement(re) => {
                self.collect_pat_idents(re.argument(self.ast), out);
            }
            BindingPatternData::ArrayPattern(ap) => {
                for id in ap.elements(self.ast).iter() {
                    if let Some(el) = self.ast.get_node_in_sub_range(id) {
                        self.collect_pat_idents(el, out);
                    }
                }
                if let Some(rest) = ap.rest(self.ast) {
                    self.collect_pat_idents(rest.argument(self.ast), out);
                }
            }
            BindingPatternData::ObjectPattern(op) => {
                for id in op.properties(self.ast).iter() {
                    let prop = self.ast.get_node_in_sub_range(id);
                    self.collect_pat_idents(prop.value(self.ast), out);
                }
                if let Some(rest) = op.rest(self.ast) {
                    self.collect_pat_idents(rest.argument(self.ast), out);
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_callable_body_expr(
        &mut self,
        proto_id: u32,
        name_str: u32,
        params: FormalParameters<B>,
        expr: Expr<B>,
        fn_node: NodeId,
        is_arrow: bool,
        is_async: bool,
    ) -> CompileResult {
        let can_rewind = matches!(
            &self.semantic,
            SemanticData::Fast(fast) if fast.has_non_top_fns && !fast.in_capture_scanned_fn
        ) && self.fn_stack.len() == 1;

        if !can_rewind {
            return self.compile_callable_body_expr_once(
                proto_id, name_str, params, expr, fn_node, is_arrow, is_async,
            );
        }

        let saved_functions_len = self.functions.len();
        let saved_template_sites_len = self.cold.as_deref().map_or(0, |c| c.template_sites.len());
        match self.compile_callable_body_expr_once(
            proto_id, name_str, params, expr, fn_node, is_arrow, is_async,
        ) {
            Ok(()) => Ok(()),
            Err(CompileFailure::NeedCaptureScan) => {
                debug_assert_eq!(self.fn_stack.len(), 2);
                let _ = self.pop_builder();
                self.functions.truncate(saved_functions_len);
                if let Some(cold) = self.cold.as_deref_mut() {
                    cold.template_sites.truncate(saved_template_sites_len);
                }
                self.scan_fast_fn_captures(params, FastFnBody::Expr(expr))?;
                if let SemanticData::Fast(fast) = &mut self.semantic {
                    fast.in_capture_scanned_fn = true;
                }
                let res = self.compile_callable_body_expr_once(
                    proto_id, name_str, params, expr, fn_node, is_arrow, is_async,
                );
                if let SemanticData::Fast(fast) = &mut self.semantic {
                    fast.in_capture_scanned_fn = false;
                    fast.captured.clear();
                }
                res
            }
            Err(e) => Err(e),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_callable_body_expr_once(
        &mut self,
        proto_id: u32,
        name_str: u32,
        params: FormalParameters<B>,
        expr: Expr<B>,
        fn_node: NodeId,
        is_arrow: bool,
        is_async: bool,
    ) -> CompileResult {
        let items = params.items(self.ast);
        let rest = params.rest(self.ast);
        let arity = items.len() as u16;
        let has_rest = rest.is_some();

        let builder = self.push_builder(name_str, arity, has_rest, is_arrow, false);
        builder.is_async = is_async;
        self.capture_derived_ctor_this();
        let outer_withs = self.active_withs;
        let has_eval_vars = self.declare_eval_var_object(fn_node);

        self.bind_formal_params_with_eval_vars(has_eval_vars, items, rest)?;

        let dst = self.cur_mut().alloc_reg();
        self.compile_expr_into(expr, dst)?;
        self.cur_mut().emit(Instr::Return { val: dst });

        if has_eval_vars {
            self.active_withs = outer_withs;
        }
        let proto = self.pop_builder();
        self.functions[proto_id as usize] = proto;
        Ok(())
    }

    /// Binds the formal parameters `items` and `rest`. With parameter expressions and a
    /// variable object for eval code (`has_eval_vars`), the declarations of the body are in an
    /// environment that is separate from the parameters (ECMA-262
    /// FunctionDeclarationInstantiation step 28). The variable object that exists while the
    /// parameters are bound holds the variables that eval code in the parameter list declares:
    /// the parameters and the later initializers see them, and the parameter bindings hide
    /// them. The body gets a second variable object, which hides the parameter bindings. Eval
    /// code in the body declares its variables there, so the functions in the parameter list
    /// do not see them, and the parameter bindings are not the ones that its `var`
    /// declarations reuse.
    fn bind_formal_params_with_eval_vars(
        &mut self,
        has_eval_vars: bool,
        items: SubRange<FormalParameterItem<B>>,
        rest: Option<FormalParameterRest<B>>,
    ) -> CompileResult {
        if !has_eval_vars || !self.has_param_expressions(items, rest) {
            return self.bind_formal_params(items, rest);
        }
        let res = self.bind_formal_params(items, rest);
        let count = self.cur().locals.len();
        self.cur_mut().cold_mut().param_env_locals = Some(count);
        self.push_eval_var_object();
        res
    }

    /// Whether the formal parameters `items` and `rest` have parameter expressions: an
    /// initializer or a destructuring pattern, which can contain a function that sees the
    /// parameters (ECMA-262 ContainsExpression).
    fn has_param_expressions(
        &self,
        items: SubRange<FormalParameterItem<B>>,
        rest: Option<FormalParameterRest<B>>,
    ) -> bool {
        items.iter().any(|id| {
            let item = self.ast.get_node_in_sub_range(id);
            match self.ast.formal_parameter_item_data(item) {
                FormalParameterItemData::FormalParameter(fp) => {
                    fp.initializer(self.ast).is_some()
                        || !matches!(
                            self.ast.formal_parameter_pattern_data(fp.pattern(self.ast)),
                            FormalParameterPatternData::BindingIdentifier(_)
                        )
                }
                _ => false,
            }
        }) || rest.is_some_and(|r| {
            !matches!(
                self.ast.formal_parameter_pattern_data(r.argument(self.ast)),
                FormalParameterPatternData::BindingIdentifier(_)
            )
        })
    }

    /// Whether a formal parameter of `items` or `rest` binds the name `name`.
    fn has_param_named(
        &self,
        items: SubRange<FormalParameterItem<B>>,
        rest: Option<FormalParameterRest<B>>,
        name: &str,
    ) -> bool {
        let mut idents = Vec::new();
        self.collect_param_idents(items, rest, &mut idents);
        idents.iter().any(|var| var.name == name)
    }

    /// Collects the binding identifiers of the formal parameters `items` and `rest` into `out`.
    fn collect_param_idents(
        &self,
        items: SubRange<FormalParameterItem<B>>,
        rest: Option<FormalParameterRest<B>>,
        out: &mut Vec<HoistedVar<'a>>,
    ) {
        let patterns = items
            .iter()
            .filter_map(|id| {
                let item = self.ast.get_node_in_sub_range(id);
                match self.ast.formal_parameter_item_data(item) {
                    FormalParameterItemData::FormalParameter(fp) => Some(fp.pattern(self.ast)),
                    _ => None,
                }
            })
            .chain(rest.map(|r| r.argument(self.ast)));
        for pat in patterns {
            // SAFETY: Every formal parameter pattern node is a binding pattern node, as in
            // `bind_formal_param_pattern`.
            let pat = unsafe { BindingPattern::from_node_id_unchecked(pat.node_id()) };
            self.collect_pat_idents(pat, out);
        }
    }

    /// Binds the captured parameter names of `items` and `rest` before the first initializer
    /// runs. All parameter names are in the parameter environment before the initializers
    /// run, so a function in an initializer sees a parameter that follows it (ECMA-262
    /// FunctionDeclarationInstantiation step 21).
    fn predeclare_param_bindings(
        &mut self,
        items: SubRange<FormalParameterItem<B>>,
        rest: Option<FormalParameterRest<B>>,
    ) {
        let mut idents = Vec::new();
        self.collect_param_idents(items, rest, &mut idents);
        for HoistedVar { name, captured, .. } in idents {
            if captured {
                // The binding is uninitialized until its parameter is bound, so a function
                // in an earlier initializer that reads it throws a `ReferenceError`.
                let storage = self.cur_mut().declare_local(Cow::Borrowed(name), true);
                let save = self.cur().next_reg;
                let reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::LoadEmpty { dst: reg });
                self.emit_store_storage(storage, reg);
                self.cur_mut().next_reg = save;
            }
        }
    }

    /// Gives each `var` and function of the body `stmts` that has the name of a captured
    /// parameter its own binding, with the value of the parameter. With parameter
    /// expressions, the declarations of the body are in a separate environment, so functions
    /// in the parameter list keep seeing the parameter (ECMA-262
    /// FunctionDeclarationInstantiation step 28).
    fn separate_body_bindings(&mut self, stmts: SubRange<Stmt<B>>) {
        let mut names = Vec::new();
        self.collect_hoisted_vars(stmts, &mut names);
        // The `var` binding of an Annex B block-level function is not created for a name that
        // is a parameter.
        names.retain(|var| !var.annex_b);
        for id in stmts.iter() {
            let stmt = self.ast.get_node_in_sub_range(id);
            if let StmtData::Declaration(decl) = self.ast.stmt_data(stmt)
                && let DeclData::Function(f) = self.ast.decl_data(decl)
                && let Some(id) = f.id(self.ast)
            {
                let node = id.node_id().into_raw();
                names.push(HoistedVar {
                    name: self.ast.get_utf8(id.name(self.ast)),
                    node,
                    captured: self.is_captured(node),
                    annex_b: false,
                });
            }
        }
        let mut seen = FxHashSet::default();
        for HoistedVar { name, captured, .. } in names {
            if !seen.insert(name) {
                continue;
            }
            let param = match self.cur().lookup_local(name) {
                Some(param @ VarStorage::LocalCell(_)) => param,
                // A parameter in a register is not visible to a function of the parameter
                // list, so a body binding that no closure captures can share the register.
                // A captured one needs a cell that starts with the value of the parameter
                // after the default initializers ran, not the argument copied at entry.
                Some(param @ VarStorage::LocalReg(_)) if captured => param,
                _ => continue,
            };
            let storage = if captured {
                VarStorage::LocalCell(self.cur_mut().num_local_cells)
            } else {
                VarStorage::LocalReg(self.cur_mut().alloc_reg())
            };
            if captured {
                self.cur_mut().num_local_cells += 1;
            }
            let scope_depth = self.cur().scope_depth;
            self.cur_mut().locals.push(LocalBinding {
                name: Cow::Borrowed(name),
                storage,
                scope_depth,
                kind: BindingKind::Mutable,
            });
            match param {
                VarStorage::LocalCell(slot) => {
                    let save = self.cur().next_reg;
                    let tmp = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::GetLocalCell { dst: tmp, slot });
                    self.emit_store_storage(storage, tmp);
                    self.cur_mut().next_reg = save;
                }
                VarStorage::LocalReg(reg) => self.emit_store_storage(storage, reg),
                VarStorage::Upvalue(_) => {}
            }
        }
    }

    fn bind_formal_params(
        &mut self,
        items: SubRange<FormalParameterItem<B>>,
        rest: Option<FormalParameterRest<B>>,
    ) -> CompileResult {
        // ECMA-262 ExpectedArgumentCount: the parameters before the first one with an
        // initializer. The rest parameter is not in `items`.
        let length = items
            .iter()
            .position(|id| {
                let item = self.ast.get_node_in_sub_range(id);
                matches!(
                    self.ast.formal_parameter_item_data(item),
                    FormalParameterItemData::FormalParameter(fp) if fp.initializer(self.ast).is_some()
                )
            })
            .unwrap_or(items.len());
        self.cur_mut().length = length as u16;
        self.collect_param_tdz_refs(items, rest);
        self.cur_mut().in_formal_params = true;
        let res = self.bind_formal_params_inner(items, rest);
        self.cur_mut().in_formal_params = false;
        res
    }

    /// Records in [`ColdModuleState::param_tdz_refs`] the references in the formal parameters `items` and
    /// `rest` that use a parameter binding before it is initialized (ECMA-262
    /// IteratorBindingInitialization of FormalParameters). The parameters bind their names in
    /// source order, so such a reference is before the binding identifier, or in the
    /// initializer of a pattern that contains the binding identifier. References in nested
    /// functions can run later and are skipped.
    fn collect_param_tdz_refs(
        &mut self,
        items: SubRange<FormalParameterItem<B>>,
        rest: Option<FormalParameterRest<B>>,
    ) {
        let SemanticData::Full {
            semantic, raw_ast, ..
        } = &self.semantic
        else {
            return;
        };
        let (semantic, raw_ast) = (*semantic, *raw_ast);
        // Only parameter initializers and patterns contain references.
        if !self.has_param_expressions(items, rest) {
            return;
        }
        let mut params: Vec<(FormalParameterPattern<B>, Option<Span>)> = Vec::new();
        for id in items.iter() {
            let item = self.ast.get_node_in_sub_range(id);
            if let FormalParameterItemData::FormalParameter(fp) =
                self.ast.formal_parameter_item_data(item)
            {
                let init = fp.initializer(self.ast).map(|e| self.ast.span(e.node_id()));
                params.push((fp.pattern(self.ast), init));
            }
        }
        if let Some(r) = rest {
            params.push((r.argument(self.ast), None));
        }
        let mut bindings = Vec::new();
        let mut initializers = Vec::new();
        for (pat, init) in params {
            bindings.clear();
            initializers.clear();
            initializers.extend(init);
            // SAFETY: Every formal parameter pattern node is a binding pattern node, as in
            // `bind_formal_param_pattern`.
            let pat = unsafe { BindingPattern::from_node_id_unchecked(pat.node_id()) };
            self.collect_param_bindings(pat, &mut initializers, &mut bindings);
            for (ident, ident_start, inits) in &bindings {
                let Some(sym) = semantic.symbol_of(*ident) else {
                    continue;
                };
                let decl_scope = semantic.scope_of_symbol(sym);
                for &ref_id in semantic.uses(sym) {
                    let reference = semantic.reference(ref_id);
                    let start = raw_ast.span(reference.node).start;
                    if start >= *ident_start
                        && !inits
                            .iter()
                            .any(|span| span.start <= start && start < span.end)
                    {
                        continue;
                    }
                    let mut scope = reference.scope;
                    let mut nested = false;
                    while scope != decl_scope {
                        let s = semantic.scope(scope);
                        if matches!(
                            s.kind,
                            ScopeKind::Function | ScopeKind::Class | ScopeKind::StaticBlock
                        ) {
                            nested = true;
                            break;
                        }
                        let Some(parent) = s.parent else {
                            nested = true;
                            break;
                        };
                        scope = parent;
                    }
                    if nested {
                        // A function in the parameter list can run before the parameter is
                        // bound, and sees the uninitialized binding of the cell.
                        self.cold_mut().tdz_refs.insert(reference.node);
                    } else {
                        self.cold_mut().param_tdz_refs.insert(reference.node);
                    }
                }
            }
        }
    }

    /// Collects the binding identifiers of the parameter pattern `pat` into `out`, each with
    /// its start position and the spans of the initializers of the patterns that contain it.
    /// `initializers` holds the initializer spans of the patterns around `pat`.
    fn collect_param_bindings(
        &self,
        pat: BindingPattern<B>,
        initializers: &mut Vec<Span>,
        out: &mut Vec<(NodeId, u32, Vec<Span>)>,
    ) {
        match self.ast.binding_pattern_data(pat) {
            BindingPatternData::BindingIdentifier(ident) => {
                let node = ident.node_id().into_raw();
                let start = self.ast.span(ident.node_id()).start;
                out.push((node, start, initializers.clone()));
            }
            BindingPatternData::AssignmentPattern(ap) => {
                initializers.push(self.ast.span(ap.right(self.ast).node_id()));
                self.collect_param_bindings(ap.left(self.ast), initializers, out);
                initializers.pop();
            }
            BindingPatternData::BindingRestElement(re) => {
                self.collect_param_bindings(re.argument(self.ast), initializers, out);
            }
            BindingPatternData::ArrayPattern(ap) => {
                for id in ap.elements(self.ast).iter() {
                    if let Some(el) = self.ast.get_node_in_sub_range(id) {
                        self.collect_param_bindings(el, initializers, out);
                    }
                }
            }
            BindingPatternData::ObjectPattern(op) => {
                for id in op.properties(self.ast).iter() {
                    let prop = self.ast.get_node_in_sub_range(id);
                    self.collect_param_bindings(prop.value(self.ast), initializers, out);
                }
                if let Some(rest) = op.rest(self.ast) {
                    self.collect_param_bindings(rest.argument(self.ast), initializers, out);
                }
            }
            _ => {}
        }
    }

    fn bind_formal_params_inner(
        &mut self,
        items: SubRange<FormalParameterItem<B>>,
        rest: Option<FormalParameterRest<B>>,
    ) -> CompileResult {
        let is_fast = self.is_fast();
        let predeclared = !is_fast && self.has_param_expressions(items, rest);
        if predeclared {
            self.predeclare_param_bindings(items, rest);
        }
        for (i, id) in items.iter().enumerate() {
            let item = self.ast.get_node_in_sub_range(id);
            let param_reg = i as u16;
            let FormalParameterItemData::FormalParameter(fp) =
                self.ast.formal_parameter_item_data(item)
            else {
                if is_fast {
                    return Err(CompileFailure::Bail);
                }
                continue;
            };

            if let Some(init) = fp.initializer(self.ast) {
                if is_fast {
                    return Err(CompileFailure::Bail);
                }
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
                let fn_name = match self.ast.formal_parameter_pattern_data(fp.pattern(self.ast)) {
                    FormalParameterPatternData::BindingIdentifier(ident) => Some(FnName::Static(
                        Cow::Borrowed(self.ast.get_utf8(ident.name(self.ast))),
                    )),
                    _ => None,
                };
                self.compile_named_expr_into(init, param_reg, fn_name)?;
                let after = self.cur().current_pc();
                self.cur_mut().patch_jump(skip, after);
                self.cur_mut().next_reg = save;
            }

            let has_init = fp.initializer(self.ast).is_some();
            self.bind_formal_param_pattern(fp.pattern(self.ast), param_reg, has_init, predeclared)?;
        }

        if let Some(rest_param) = rest {
            if is_fast {
                return Err(CompileFailure::Bail);
            }
            let rest_reg = items.len() as u16;
            self.bind_formal_param_pattern(
                rest_param.argument(self.ast),
                rest_reg,
                false,
                predeclared,
            )?;
        }
        Ok(())
    }

    fn bind_formal_param_pattern(
        &mut self,
        pat: FormalParameterPattern<B>,
        param_reg: u16,
        has_init: bool,
        predeclared: bool,
    ) -> CompileResult {
        match self.ast.formal_parameter_pattern_data(pat) {
            FormalParameterPatternData::BindingIdentifier(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast));
                if self.is_fast() {
                    let locals = &self.cur().locals;
                    if locals.len() >= FAST_ANALYZE_LINEAR_LIMIT
                        || locals.iter().any(|b| b.name == name)
                    {
                        return Err(CompileFailure::Bail);
                    }
                }
                let captured = self.cur().param_cells_for_arguments
                    || self.is_captured(ident.node_id().into_raw());
                if captured {
                    // `predeclare_param_bindings` already bound the name to a cell.
                    let existing = match self.cur().lookup_local(name) {
                        Some(VarStorage::LocalCell(slot)) if predeclared => Some(slot),
                        _ => None,
                    };
                    let slot = existing.unwrap_or_else(|| {
                        let slot = self.cur().num_local_cells;
                        self.cur_mut().num_local_cells += 1;
                        slot
                    });
                    if has_init || existing.is_some() {
                        // The cell must hold the value after the default initializer runs,
                        // not the argument copied at frame entry. A predeclared cell holds
                        // the uninitialized sentinel until its parameter is bound.
                        self.cur_mut().emit(Instr::SetLocalCell {
                            slot,
                            src: param_reg,
                        });
                    } else {
                        self.cur_mut().captured_params.push((param_reg, slot));
                    }
                    if existing.is_none() {
                        self.cur_mut().locals.push(LocalBinding {
                            name: Cow::Borrowed(name),
                            storage: VarStorage::LocalCell(slot),
                            scope_depth: 0,
                            kind: BindingKind::Mutable,
                        });
                    }
                } else {
                    self.cur_mut().locals.push(LocalBinding {
                        name: Cow::Borrowed(name),
                        storage: VarStorage::LocalReg(param_reg),
                        scope_depth: 0,
                        kind: BindingKind::Mutable,
                    });
                }
                Ok(())
            }
            FormalParameterPatternData::ArrayPattern(ap) => {
                if self.is_fast() {
                    return Err(CompileFailure::Bail);
                }
                let bp = unsafe { BindingPattern::from_node_id_unchecked(ap.node_id()) };
                self.bind_pattern(bp, param_reg, false, true)
            }
            FormalParameterPatternData::ObjectPattern(op) => {
                if self.is_fast() {
                    return Err(CompileFailure::Bail);
                }
                let bp = unsafe { BindingPattern::from_node_id_unchecked(op.node_id()) };
                self.bind_pattern(bp, param_reg, false, true)
            }
        }
    }

    /// Compiles the class `cls` and leaves its constructor in `dst`.
    ///
    /// An anonymous class is named by `inferred_name` (ECMA-262 NamedEvaluation), else `""`.
    fn compile_class_into(
        &mut self,
        cls: Class<B>,
        dst: u16,
        bind_decl: bool,
        inferred_name: Option<FnName<'a>>,
    ) -> CompileResult<Option<&'a str>> {
        self.class_depth += 1;
        let res = self.compile_class_body_into(cls, dst, bind_decl, inferred_name);
        self.class_depth -= 1;
        res
    }

    fn compile_class_body_into(
        &mut self,
        cls: Class<B>,
        dst: u16,
        bind_decl: bool,
        inferred_name: Option<FnName<'a>>,
    ) -> CompileResult<Option<&'a str>> {
        let name = cls
            .id(self.ast)
            .map(|id| self.ast.get_utf8(id.name(self.ast)));
        let class_name = match (name, &inferred_name) {
            (Some(n), _) => Cow::Borrowed(n),
            (None, Some(FnName::Static(n))) => n.clone(),
            (None, _) => Cow::Borrowed(""),
        };
        let has_super = cls.super_class(self.ast).is_some();

        let elements = cls.body(self.ast).body(self.ast);
        let class_decorators = cls.decorators(self.ast);
        let has_class_decorators = !class_decorators.is_empty();
        let decorated_class_name = has_class_decorators.then(|| class_name.clone());
        let has_decorators = has_class_decorators
            || elements.iter().any(|id| {
                let elem = self.ast.get_node_in_sub_range(id);
                self.element_decorators(elem).is_some()
            });
        if has_decorators {
            if self.is_fast() {
                return Err(CompileFailure::Bail);
            }
            self.check_decorated_elements(cls)?;
        }

        // Capture outer declaration scope before entering any synthetic class scope so the
        // class binding remains visible after the synthetic scope is left.
        let outer_is_global = self.cur().is_top_level && self.cur().scope_depth == 0;
        let is_module_top =
            self.is_module && self.cur().is_top_level && self.cur().scope_depth == 1;
        let decl_storage = if bind_decl
            && !outer_is_global
            && let Some(cname) = name
        {
            let storage = if is_module_top {
                self.resolve_variable(cname).unwrap_or_else(|| {
                    let captured = cls
                        .id(self.ast)
                        .is_some_and(|id| self.is_captured(id.node_id().into_raw()));
                    self.cur_mut().declare_local(Cow::Borrowed(cname), captured)
                })
            } else {
                let captured = cls
                    .id(self.ast)
                    .is_some_and(|id| self.is_captured(id.node_id().into_raw()));
                self.cur_mut().declare_local(Cow::Borrowed(cname), captured)
            };
            Some(storage)
        } else {
            None
        };

        let has_computed_keys = elements.iter().any(|id| {
            let elem = self.ast.get_node_in_sub_range(id);
            match self.ast.class_element_data(elem) {
                ClassElementData::PropertyDefinition(pd) => pd.computed(self.ast),
                ClassElementData::MethodDefinition(md) => {
                    md.kind(self.ast) != MethodDefinitionKind::Constructor && md.computed(self.ast)
                }
                _ => false,
            }
        });
        let has_private_members = elements.iter().any(|id| {
            let elem = self.ast.get_node_in_sub_range(id);
            match self.ast.class_element_data(elem) {
                ClassElementData::MethodDefinition(md) => {
                    !md.computed(self.ast) && self.private_key_name(md.key(self.ast)).is_some()
                }
                ClassElementData::PropertyDefinition(pd) => {
                    self.has_accessor_slot(pd)
                        || !pd.computed(self.ast)
                            && self.private_key_name(pd.key(self.ast)).is_some()
                }
                _ => false,
            }
        });
        // Evaluate the class decorators in source order before the heritage. They run in the
        // scope around the class, so the inner binding of the class name does not shadow the
        // variables that they use. Their registers stay allocated until the end of the class
        // definition.
        let save = self.cur().next_reg;
        let mut class_dec_regs = Vec::new();
        for id in class_decorators.iter() {
            let dec = self.ast.get_node_in_sub_range(id);
            class_dec_regs.push(self.compile_decorator_expr(dec.expression(self.ast))?);
        }

        // The class body sees an immutable binding of the class name, also for a declaration,
        // which is separate from the mutable binding that the declaration creates.
        let entered_class_scope =
            has_computed_keys || has_private_members || name.is_some() || has_decorators;
        if entered_class_scope {
            self.enter_scope();
        }
        let inner_binding = name.map(|name| {
            if has_super || has_computed_keys || has_decorators {
                self.predeclare_tdz_class(cls, true, true, self.ast.span(cls.node_id()).end, false);
            }
            self.cur_mut()
                .declare_local_with_const(Cow::Borrowed(name), true, true)
        });

        // The private slot that stores the value of each `accessor` field, and the binding
        // of the brand that the slot belongs to.
        let mut accessor_storage: FxHashMap<usize, (String, u32)> = FxHashMap::default();

        // Allocate a fresh runtime private brand per class evaluation if this class declares private members.
        if has_private_members {
            let synth_id = self.next_synth_id;
            self.next_synth_id += 1;
            let brand_var = format!("<priv_brand:{synth_id}>");
            let storage =
                self.cur_mut()
                    .declare_local_with_const(Cow::Owned(brand_var.clone()), true, true);
            let VarStorage::LocalCell(slot) = storage else {
                unreachable!()
            };
            let brand_save = self.cur().next_reg;
            let brand_reg = self.cur_mut().alloc_reg();
            self.cur_mut()
                .emit(Instr::AllocPrivateBrand { dst: brand_reg });
            self.cur_mut().emit(Instr::ReboxLocalCell { slot });
            self.cur_mut().emit(Instr::SetLocalCell {
                slot,
                src: brand_reg,
            });
            self.cur_mut().next_reg = brand_save;

            for (elem_idx, id) in elements.iter().enumerate() {
                let elem = self.ast.get_node_in_sub_range(id);
                if let ClassElementData::PropertyDefinition(pd) = self.ast.class_element_data(elem)
                    && self.has_accessor_slot(pd)
                {
                    let slot = self.next_private_slot;
                    self.next_private_slot += 1;
                    accessor_storage.insert(elem_idx, (brand_var.clone(), slot));
                }
            }

            self.cold_mut()
                .private_scopes
                .push((brand_var, FxHashMap::default()));
            for id in elements.iter() {
                let elem = self.ast.get_node_in_sub_range(id);
                match self.ast.class_element_data(elem) {
                    ClassElementData::MethodDefinition(md) => {
                        if !md.computed(self.ast)
                            && let Some(pname) = self.private_key_name(md.key(self.ast))
                            && !self
                                .cold
                                .as_deref()
                                .unwrap()
                                .private_scopes
                                .last()
                                .unwrap()
                                .1
                                .contains_key(pname)
                        {
                            self.alloc_private_slot(pname);
                        }
                    }
                    ClassElementData::PropertyDefinition(pd) => {
                        if !pd.computed(self.ast)
                            && let Some(pname) = self.private_key_name(pd.key(self.ast))
                            && !self
                                .cold
                                .as_deref()
                                .unwrap()
                                .private_scopes
                                .last()
                                .unwrap()
                                .1
                                .contains_key(pname)
                        {
                            self.alloc_private_slot(pname);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Create the lists that `addInitializer` fills. These registers stay allocated until
        // the end of the class definition.
        let has_instance_method_decorators = elements.iter().any(|id| {
            let elem = self.ast.get_node_in_sub_range(id);
            self.is_decorated_method(elem, false)
        });
        let has_static_method_decorators = elements.iter().any(|id| {
            let elem = self.ast.get_node_in_sub_range(id);
            self.is_decorated_method(elem, true)
        });
        let class_inits_reg = has_class_decorators.then(|| self.emit_new_empty_array());
        let static_inits_reg = has_static_method_decorators.then(|| self.emit_new_empty_array());
        let instance_inits_var = if has_instance_method_decorators {
            let reg = self.emit_new_empty_array();
            let var = self.declare_synth_cell("dec_inits");
            self.create_synth_cell(&var);
            self.store_synth_cell(&var, reg);
            Some(var)
        } else {
            None
        };
        // The value of the class before the class decorators replace it.
        let original_class_reg = has_class_decorators.then(|| self.cur_mut().alloc_reg());
        // The static elements are defined on the class that the class definition created
        // and run with it as `this`, not on a class that a decorator returns. It is also the
        // home object of their initializers.
        let static_home = original_class_reg.unwrap_or(dst);

        // Evaluate heritage (`extends`) and capture its `prototype` before computed
        // element keys run (ECMA-262 ClassDefinitionEvaluation).
        let proto_key = self.intern_str("prototype");
        let super_info = if let Some(super_cls) = cls.super_class(self.ast) {
            let super_reg = self.cur_mut().alloc_reg();
            self.compile_expr_into(super_cls, super_reg)?;
            let super_proto_reg = self.cur_mut().alloc_reg();
            // `extends null` gives the class prototype a null `[[Prototype]]` without
            // reading `null.prototype`.
            self.cur_mut().emit(Instr::LoadNull {
                dst: super_proto_reg,
            });
            let is_null_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::StrictEq {
                dst: is_null_reg,
                lhs: super_reg,
                rhs: super_proto_reg,
            });
            let skip_get = self.cur_mut().emit(Instr::JumpIfTrue {
                cond: is_null_reg,
                target: 0,
            });
            let ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::GetProp {
                dst: super_proto_reg,
                obj: super_reg,
                key: proto_key,
                ic,
            });
            let after_get = self.cur().current_pc();
            self.cur_mut().patch_jump(skip_get, after_get);
            self.cur_mut().next_reg = super_proto_reg + 1;
            Some((super_reg, super_proto_reg))
        } else {
            None
        };

        // Evaluate all computed element property keys once in source order at class definition time.
        let mut computed_field_keys: FxHashMap<usize, String> = FxHashMap::default();
        let mut computed_method_keys: FxHashMap<usize, u16> = FxHashMap::default();
        let mut element_dec_regs: FxHashMap<usize, Vec<(u16, u16)>> = FxHashMap::default();
        for (elem_idx, id) in elements.iter().enumerate() {
            let elem = self.ast.get_node_in_sub_range(id);
            if let Some(decorators) = self.element_decorators(elem) {
                let mut regs = Vec::new();
                for dec_id in decorators.iter() {
                    let dec = self.ast.get_node_in_sub_range(dec_id);
                    regs.push(self.compile_decorator_expr(dec.expression(self.ast))?);
                }
                element_dec_regs.insert(elem_idx, regs);
            }
            match self.ast.class_element_data(elem) {
                ClassElementData::PropertyDefinition(pd) if pd.computed(self.ast) => {
                    let key_save = self.cur().next_reg;
                    let key_reg = self.cur_mut().alloc_reg();
                    self.compile_property_key_expr(pd.key(self.ast), key_reg)?;
                    self.cur_mut().emit(Instr::ToPropKey {
                        dst: key_reg,
                        src: key_reg,
                    });
                    let synth_id = self.next_synth_id;
                    self.next_synth_id += 1;
                    let synth_name = format!("<cls_key:{synth_id}>");
                    let storage = self.cur_mut().declare_local_with_const(
                        Cow::Owned(synth_name.clone()),
                        true,
                        true,
                    );
                    let VarStorage::LocalCell(slot) = storage else {
                        unreachable!()
                    };
                    self.cur_mut().emit(Instr::ReboxLocalCell { slot });
                    self.cur_mut()
                        .emit(Instr::SetLocalCell { slot, src: key_reg });
                    self.cur_mut().next_reg = key_save;
                    computed_field_keys.insert(elem_idx, synth_name);
                }
                ClassElementData::MethodDefinition(md)
                    if md.kind(self.ast) != MethodDefinitionKind::Constructor
                        && md.computed(self.ast) =>
                {
                    let key_reg = self.cur_mut().alloc_reg();
                    self.compile_property_key_expr(md.key(self.ast), key_reg)?;
                    self.cur_mut().emit(Instr::ToPropKey {
                        dst: key_reg,
                        src: key_reg,
                    });
                    computed_method_keys.insert(elem_idx, key_reg);
                }
                _ => {}
            }
        }

        // Partition class elements
        let mut ctor_fn = None;
        let mut instance_methods = Vec::new();
        let mut instance_private_methods = Vec::new();
        let mut instance_fields = Vec::new();
        let mut static_methods = Vec::new();
        let mut static_inits = Vec::new();

        for (elem_idx, id) in elements.iter().enumerate() {
            let elem = self.ast.get_node_in_sub_range(id);
            match self.ast.class_element_data(elem) {
                ClassElementData::MethodDefinition(md) => {
                    if md.kind(self.ast) == MethodDefinitionKind::Constructor {
                        ctor_fn = Some(md.value(self.ast));
                    } else if md.r#static(self.ast) {
                        static_methods.push((elem_idx, md));
                    } else if !md.computed(self.ast)
                        && self.private_key_name(md.key(self.ast)).is_some()
                    {
                        instance_private_methods.push((elem_idx, md));
                    } else {
                        instance_methods.push((elem_idx, md));
                    }
                }
                ClassElementData::PropertyDefinition(pd) => {
                    if pd.r#static(self.ast) {
                        static_inits.push((elem_idx, elem));
                    } else {
                        instance_fields.push((elem_idx, pd));
                    }
                }
                ClassElementData::StaticBlock(_) => {
                    static_inits.push((elem_idx, elem));
                }
                _ => {}
            }
        }

        // A decorated field keeps the initializers that its decorators return, and the
        // initializers that they add with `addInitializer`, in two synthetic bindings that
        // the field definition reads.
        let mut field_dec_cells: FxHashMap<usize, (String, String)> = FxHashMap::default();
        for (elem_idx, id) in elements.iter().enumerate() {
            let elem = self.ast.get_node_in_sub_range(id);
            if matches!(
                self.ast.class_element_data(elem),
                ClassElementData::PropertyDefinition(_)
            ) && element_dec_regs.contains_key(&elem_idx)
            {
                let value_inits = self.declare_synth_cell("dec_field_init");
                let extra_inits = self.declare_synth_cell("dec_field_extra");
                self.create_synth_cell(&value_inits);
                self.create_synth_cell(&extra_inits);
                field_dec_cells.insert(elem_idx, (value_inits, extra_inits));
            }
        }

        // Compile constructor (explicit or default).
        // The arrow functions of a derived class constructor read the constructor function
        // from a synthetic binding (see `FunctionBuilder::derived_ctor_fn_var`). Only an arrow
        // function that calls `super()`, or that is created before `super()` binds `this`,
        // needs it: a later one captures the bound `this`.
        let derived_ctor_fn_var = match ctor_fn {
            Some(cf)
                if has_super
                    && (self.contains_arrow_function(self.unbound_this_span(cf))
                        || ArrowSuperCallFinder::find(self.ast, cf)) =>
            {
                let synth_id = self.next_synth_id;
                self.next_synth_id += 1;
                let var = format!("<derived_ctor:{synth_id}>");
                self.cur_mut()
                    .declare_local_with_const(Cow::Owned(var.clone()), true, true);
                Some(var)
            }
            _ => None,
        };
        let ctor_proto_id = if let Some(cf) = ctor_fn {
            if has_super {
                self.cold_mut().pending_derived_ctor = Some(derived_ctor_fn_var.clone());
            }
            let res = self.compile_function_into(cf, None, false, Some(class_name));
            if let Some(cold) = self.cold.as_deref_mut() {
                cold.pending_derived_ctor = None;
            }
            res?
        } else {
            let id = self.functions.len() as u32;
            let cname = self.intern_cow(class_name);
            let mut fb: FunctionBuilder<'a, B> =
                FunctionBuilder::new(cname, 0, has_super, false, false);
            if has_super {
                // Default derived constructor forwards arguments via `super(...args)`.
                let r = fb.alloc_reg();
                fb.emit(Instr::SuperCall {
                    dst: r,
                    args_start: 0,
                    argc: u16::MAX, // sentinel: forward rest args array at reg 0
                });
                fb.emit(Instr::Return { val: r });
            } else {
                let r = fb.alloc_reg();
                fb.emit(Instr::LoadUndef { dst: r });
                fb.emit(Instr::Return { val: r });
            }
            self.functions.push(fb.finish());
            id
        };
        self.functions[ctor_proto_id as usize].is_class_constructor = true;
        // The constructor function has the source text of the whole class.
        self.set_function_source(ctor_proto_id, self.ast.span(cls.node_id()));

        // The class evaluation creates each instance private method or accessor function
        // once, and every instance shares it (ECMA-262 ClassDefinitionEvaluation). The
        // functions live in synthetic bindings that the field initializer captures.
        // The getter and the setter of a decorated private `accessor` field follow them.
        let mut instance_private_fns: Vec<InstancePrivateFn<'a>> = Vec::new();
        for &(elem_idx, md) in &instance_private_methods {
            instance_private_fns.push(InstancePrivateFn {
                elem_idx,
                name: self.private_key_name(md.key(self.ast)).unwrap(),
                var: self.declare_synth_cell("priv_method"),
                kind: self.private_method_kind(md),
            });
        }
        for &(elem_idx, pd) in &instance_fields {
            if accessor_storage.contains_key(&elem_idx)
                && !pd.computed(self.ast)
                && let Some(name) = self.private_key_name(pd.key(self.ast))
            {
                for kind in [PRIVATE_KIND_GET, PRIVATE_KIND_SET] {
                    let var = self.declare_synth_cell("priv_accessor");
                    self.create_synth_cell(&var);
                    instance_private_fns.push(InstancePrivateFn {
                        elem_idx,
                        name,
                        var,
                        kind,
                    });
                }
            }
        }

        // Compile instance field + private method initializer function if needed.
        let field_init_proto_id = if !instance_fields.is_empty()
            || !instance_private_methods.is_empty()
            || instance_inits_var.is_some()
        {
            let init_id = self.reserve_proto();
            let init_name = self.intern_str("<field_init>");
            self.push_builder(init_name, 0, false, false, false)
                .is_field_init = true;

            let this_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::LoadThis { dst: this_reg });

            // Install instance private methods & accessors first.
            for private_fn in &instance_private_fns {
                let mreg = self.cur_mut().alloc_reg();
                self.emit_load_lexical_var(mreg, &private_fn.var);
                self.emit_define_private(this_reg, private_fn.name, mreg, private_fn.kind);
            }

            // The initializers that instance method decorators add run before the fields.
            if let Some(var) = &instance_inits_var {
                self.emit_run_decorator_initializers(var, this_reg, None);
            }

            // Initialize instance fields (public and private).
            for &(elem_idx, pd) in &instance_fields {
                let key_reg = computed_field_keys.get(&elem_idx).map(|key_var| {
                    let key_reg = self.cur_mut().alloc_reg();
                    self.emit_load_lexical_var(key_reg, key_var);
                    key_reg
                });
                let val_reg = self.cur_mut().alloc_reg();
                if let Some(init_expr) = pd.value(self.ast) {
                    let fn_name = self.field_fn_name(pd, key_reg);
                    self.compile_named_expr_into(init_expr, val_reg, fn_name)?;
                } else {
                    self.cur_mut().emit(Instr::LoadUndef { dst: val_reg });
                }
                if let Some((value_inits, _)) = field_dec_cells.get(&elem_idx) {
                    self.emit_run_decorator_initializers(value_inits, this_reg, Some(val_reg));
                }
                if let Some((brand_var, slot)) = accessor_storage.get(&elem_idx) {
                    self.emit_define_private_slot(this_reg, brand_var, *slot, val_reg, 0);
                } else if !pd.computed(self.ast)
                    && let Some(pname) = self.private_key_name(pd.key(self.ast))
                {
                    self.emit_define_private(this_reg, pname, val_reg, 0);
                } else if let Some(key_reg) = key_reg {
                    self.cur_mut().emit(Instr::DefineDataProp {
                        obj: this_reg,
                        key: key_reg,
                        val: val_reg,
                    });
                } else if let Some(fname) = self.static_property_key_name(pd.key(self.ast)) {
                    let key_id = self.intern_cow(fname);
                    self.cur_mut().emit(Instr::DefineOwnProp {
                        obj: this_reg,
                        key: key_id,
                        val: val_reg,
                    });
                }
                if let Some((_, extra_inits)) = field_dec_cells.get(&elem_idx) {
                    self.emit_run_decorator_initializers(extra_inits, this_reg, None);
                }
            }

            let undef = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::LoadUndef { dst: undef });
            self.cur_mut().emit(Instr::Return { val: undef });
            let proto = self.pop_builder();
            self.functions[init_id as usize] = proto;
            Some(init_id)
        } else {
            None
        };

        self.cur_mut().emit(Instr::MakeClosure {
            dst,
            proto_id: ctor_proto_id,
        });
        if let Some(var) = &derived_ctor_fn_var {
            let Some(VarStorage::LocalCell(slot)) = self.cur().lookup_local(var) else {
                unreachable!("derived constructor binding is a local cell")
            };
            // The constructor closure already captured this cell, so it is not reboxed.
            self.cur_mut().emit(Instr::SetLocalCell { slot, src: dst });
        }
        if let Some(binding) = inner_binding {
            self.emit_store_storage(binding, dst);
        }
        if name.is_none()
            && let Some(FnName::Key { reg, prefix }) = inferred_name
        {
            self.cur_mut().emit(Instr::SetFunctionName {
                func: dst,
                key: reg,
                prefix,
            });
        }

        let proto_reg = self.cur_mut().alloc_reg();
        let ic = self.cur_mut().alloc_ic();
        self.cur_mut().emit(Instr::GetProp {
            dst: proto_reg,
            obj: dst,
            key: proto_key,
            ic,
        });
        self.cur_mut().emit(Instr::SetHomeObject {
            func: dst,
            home: proto_reg,
        });

        for ((_, md), private_fn) in instance_private_methods.iter().zip(&instance_private_fns) {
            let mname = self.method_fn_name(*md);
            let mproto = self.compile_function_into(md.value(self.ast), None, false, mname)?;
            self.functions[mproto as usize].is_method = true;
            self.set_function_source(mproto, self.method_source_span(*md));
            let fn_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::MakeClosure {
                dst: fn_reg,
                proto_id: mproto,
            });
            self.cur_mut().emit(Instr::SetHomeObject {
                func: fn_reg,
                home: proto_reg,
            });
            self.create_synth_cell(&private_fn.var);
            self.store_synth_cell(&private_fn.var, fn_reg);
            self.cur_mut().next_reg = proto_reg + 1;
        }

        if let Some(init_proto) = field_init_proto_id {
            let init_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::MakeClosure {
                dst: init_reg,
                proto_id: init_proto,
            });
            self.cur_mut().emit(Instr::SetHomeObject {
                func: init_reg,
                home: proto_reg,
            });
            self.cur_mut().emit(Instr::SetFieldInit {
                func: dst,
                init_fn: init_reg,
            });
            self.cur_mut().next_reg = proto_reg + 1;
        }

        if let Some((super_reg, super_proto_reg)) = super_info {
            self.cur_mut().emit(Instr::SetProto {
                obj: proto_reg,
                proto: super_proto_reg,
            });
            self.cur_mut().emit(Instr::SetSuperCtor {
                func: dst,
                super_ctor: super_reg,
            });
        }

        // Create the decorated methods and getters/setters, apply the decorators of the
        // decorated elements, and then define the methods and getters/setters, all in the
        // order of the specification. An instance element goes to the prototype and a
        // static element to the constructor. A method decorator receives the method and can
        // replace it.
        let mut members: Vec<(usize, ClassMember<B>)> = Vec::new();
        members.extend(
            instance_methods
                .into_iter()
                .map(|(elem_idx, md)| (elem_idx, ClassMember::Method(md, false))),
        );
        members.extend(
            static_methods
                .into_iter()
                .map(|(elem_idx, md)| (elem_idx, ClassMember::Method(md, true))),
        );
        members.extend(
            instance_private_methods
                .into_iter()
                .filter(|(elem_idx, _)| element_dec_regs.contains_key(elem_idx))
                .map(|(elem_idx, md)| (elem_idx, ClassMember::Method(md, false))),
        );
        for (elem_idx, id) in elements.iter().enumerate() {
            let elem = self.ast.get_node_in_sub_range(id);
            if let ClassElementData::PropertyDefinition(pd) = self.ast.class_element_data(elem) {
                if accessor_storage.contains_key(&elem_idx) {
                    members.push((elem_idx, ClassMember::Accessor(pd)));
                } else if field_dec_cells.contains_key(&elem_idx) {
                    members.push((elem_idx, ClassMember::DecoratedField(pd)));
                }
            }
        }
        members.sort_by_key(|(elem_idx, _)| *elem_idx);

        // Create the closures of the decorated methods, so that their decorators can
        // replace them. The registers stay allocated until the methods are defined.
        let mut decorated_fn_regs: FxHashMap<usize, u16> = FxHashMap::default();
        for &(elem_idx, ref member) in &members {
            if let ClassMember::Method(md, is_static) = *member
                && element_dec_regs.contains_key(&elem_idx)
            {
                let fn_reg = self.cur_mut().alloc_reg();
                let keep = self.cur().next_reg;
                let private_fn = instance_private_fns
                    .iter()
                    .find(|private_fn| private_fn.elem_idx == elem_idx);
                if let Some(private_fn) = private_fn {
                    self.emit_load_lexical_var(fn_reg, &private_fn.var);
                } else {
                    let computed_key = computed_method_keys.get(&elem_idx).copied();
                    self.emit_method_closure(fn_reg, md, is_static, computed_key, dst, proto_reg)?;
                }
                self.cur_mut().next_reg = keep;
                decorated_fn_regs.insert(elem_idx, fn_reg);
            }
        }
        // The same for the getter and the setter of a decorated `accessor` field.
        let mut decorated_accessor_regs: FxHashMap<usize, (u16, u16)> = FxHashMap::default();
        for &(elem_idx, ref member) in &members {
            if let ClassMember::Accessor(pd) = *member
                && element_dec_regs.contains_key(&elem_idx)
            {
                let regs = self.cur_mut().alloc_regs(2);
                let keep = self.cur().next_reg;
                let (brand_var, slot) = &accessor_storage[&elem_idx];
                let key_reg = self.emit_field_key(pd, computed_field_keys.get(&elem_idx))?;
                self.emit_accessor_fn(regs, pd, false, key_reg, brand_var, *slot);
                self.emit_accessor_fn(regs + 1, pd, true, key_reg, brand_var, *slot);
                self.cur_mut().next_reg = keep;
                decorated_accessor_regs.insert(elem_idx, (regs, regs + 1));
            }
        }
        let members_base = self.cur().next_reg;

        // Apply the decorators of the elements: static methods, getters, setters and accessors
        // first, then instance ones, then static fields, then instance fields. The decorators of
        // each group run in source order.
        for pass in 0..4 {
            for &(elem_idx, ref member) in &members {
                match *member {
                    ClassMember::Method(md, is_static) if pass == usize::from(!is_static) => {
                        let Some(dec_regs) = element_dec_regs.get(&elem_idx) else {
                            continue;
                        };
                        let fn_reg = decorated_fn_regs[&elem_idx];
                        let kind = match md.kind(self.ast) {
                            MethodDefinitionKind::Get => DECORATOR_KIND_GETTER,
                            MethodDefinitionKind::Set => DECORATOR_KIND_SETTER,
                            _ => DECORATOR_KIND_METHOD,
                        } | if is_static { DECORATOR_FLAG_STATIC } else { 0 };
                        let computed_key = computed_method_keys.get(&elem_idx).copied();
                        let name_reg = self.emit_element_key(md.key(self.ast), computed_key)?;
                        let inits_reg = if is_static {
                            static_inits_reg
                                .expect("a decorated static method has an initializer list")
                        } else {
                            let var = instance_inits_var
                                .as_deref()
                                .expect("a decorated instance method has an initializer list");
                            let inits_reg = self.cur_mut().alloc_reg();
                            self.emit_load_lexical_var(inits_reg, var);
                            inits_reg
                        };
                        let target = DecoratorTarget {
                            kind,
                            name_reg,
                            inits_reg,
                            private_access: self.compile_private_access(
                                md.key(self.ast),
                                md.computed(self.ast),
                                kind,
                            )?,
                        };
                        self.emit_apply_decorators(dec_regs, target, fn_reg, None);
                        self.cur_mut().next_reg = members_base;
                    }
                    ClassMember::DecoratedField(pd)
                        if pass == if pd.r#static(self.ast) { 2 } else { 3 } =>
                    {
                        self.emit_decorate_field(
                            pd,
                            &element_dec_regs[&elem_idx],
                            &field_dec_cells[&elem_idx],
                            computed_field_keys.get(&elem_idx),
                        )?;
                        self.cur_mut().next_reg = members_base;
                    }
                    ClassMember::Accessor(pd)
                        if pass == usize::from(!pd.r#static(self.ast))
                            && element_dec_regs.contains_key(&elem_idx) =>
                    {
                        self.emit_decorate_accessor(
                            pd,
                            &element_dec_regs[&elem_idx],
                            &field_dec_cells[&elem_idx],
                            computed_field_keys.get(&elem_idx),
                            decorated_accessor_regs[&elem_idx],
                        )?;
                        self.cur_mut().next_reg = members_base;
                    }
                    _ => {}
                }
            }
        }

        // The field initializer installs the private functions that the decorators returned.
        for private_fn in &instance_private_fns {
            let elem_idx = &private_fn.elem_idx;
            if let Some(&fn_reg) = decorated_fn_regs.get(elem_idx) {
                self.store_synth_cell(&private_fn.var, fn_reg);
            } else if let Some(&(get_reg, set_reg)) = decorated_accessor_regs.get(elem_idx) {
                let is_getter = private_fn.kind == PRIVATE_KIND_GET;
                self.store_synth_cell(&private_fn.var, if is_getter { get_reg } else { set_reg });
            }
        }

        // Define the methods and getters/setters in source order. The field initializer
        // defines the private ones of an instance.
        for &(elem_idx, ref member) in &members {
            if let ClassMember::Accessor(pd) = *member {
                let (get_reg, set_reg) = match decorated_accessor_regs.get(&elem_idx) {
                    Some(&regs) => regs,
                    None => {
                        let regs = self.cur_mut().alloc_regs(2);
                        let (brand_var, slot) = &accessor_storage[&elem_idx];
                        let key_reg =
                            self.emit_field_key(pd, computed_field_keys.get(&elem_idx))?;
                        self.emit_accessor_fn(regs, pd, false, key_reg, brand_var, *slot);
                        self.emit_accessor_fn(regs + 1, pd, true, key_reg, brand_var, *slot);
                        (regs, regs + 1)
                    }
                };
                let home = if pd.r#static(self.ast) {
                    dst
                } else {
                    proto_reg
                };
                if !pd.computed(self.ast)
                    && let Some(pname) = self.private_key_name(pd.key(self.ast))
                {
                    if pd.r#static(self.ast) {
                        self.emit_define_private(dst, pname, get_reg, PRIVATE_KIND_GET);
                        self.emit_define_private(dst, pname, set_reg, PRIVATE_KIND_SET);
                    }
                    self.cur_mut().next_reg = members_base;
                    continue;
                }
                let key_reg = self.emit_field_key(pd, computed_field_keys.get(&elem_idx))?;
                for (func, kind) in [(get_reg, METHOD_KIND_GET), (set_reg, METHOD_KIND_SET)] {
                    self.cur_mut().emit(Instr::DefineMethod {
                        obj: home,
                        key: key_reg,
                        func,
                        kind,
                    });
                }
                self.cur_mut().next_reg = members_base;
                continue;
            }
            let ClassMember::Method(md, is_static) = *member else {
                continue;
            };
            let home = if is_static { dst } else { proto_reg };
            let computed_key = computed_method_keys.get(&elem_idx).copied();
            let fn_reg = match decorated_fn_regs.get(&elem_idx) {
                Some(&fn_reg) => fn_reg,
                None => {
                    let fn_reg = self.cur_mut().alloc_reg();
                    self.emit_method_closure(fn_reg, md, is_static, computed_key, dst, proto_reg)?;
                    fn_reg
                }
            };
            if !md.computed(self.ast)
                && let Some(pname) = self.private_key_name(md.key(self.ast))
            {
                if is_static {
                    self.emit_define_private(dst, pname, fn_reg, self.private_method_kind(md));
                }
            } else {
                self.emit_install_class_method(home, fn_reg, md, computed_key)?;
            }
            self.cur_mut().next_reg = members_base;
        }
        self.cur_mut().next_reg = proto_reg + 1;

        // The class decorators receive the finished class, last decorator first, and each
        // can replace it. The replacement is the class that the bindings, the static
        // elements and the result of the class definition use.
        if let Some(original_class_reg) = original_class_reg {
            self.cur_mut().emit(Instr::Move {
                dst: original_class_reg,
                src: dst,
            });
            let name_reg = self.cur_mut().alloc_reg();
            let decorated_class_name = decorated_class_name.unwrap_or_default();
            match (&inferred_name, decorated_class_name.is_empty()) {
                (_, false) => {
                    let sid = self.intern_cow(decorated_class_name);
                    let cid = self.add_const(ConstValue::Str(sid));
                    self.cur_mut().emit(Instr::LoadConst {
                        dst: name_reg,
                        idx: cid,
                    });
                }
                (Some(FnName::Key { reg, .. }), true) => {
                    self.cur_mut().emit(Instr::Move {
                        dst: name_reg,
                        src: *reg,
                    });
                }
                _ => {
                    self.cur_mut().emit(Instr::LoadUndef { dst: name_reg });
                }
            }
            let inits_reg = class_inits_reg.expect("a decorated class has an initializer list");
            let target = DecoratorTarget {
                kind: DECORATOR_KIND_CLASS,
                name_reg,
                inits_reg,
                private_access: None,
            };
            self.emit_apply_decorators(&class_dec_regs, target, dst, None);
            self.cur_mut().next_reg = proto_reg + 1;
            if let Some(binding) = inner_binding {
                self.emit_store_storage(binding, dst);
            }
        }

        // Bind class declaration name before static fields/blocks run (ECMA-262).
        if bind_decl && let Some(cname) = name {
            if outer_is_global {
                let name_id = self.intern_str(cname);
                self.cur_mut().emit(Instr::InitGlobal {
                    name: name_id,
                    src: dst,
                });
            } else if let Some(storage) = decl_storage {
                self.emit_store_storage(storage, dst);
            }
        }

        // The initializers that static method decorators add run before the static fields.
        if let Some(inits_reg) = static_inits_reg {
            self.emit_run_initializers_reg(inits_reg, static_home, None);
        }

        // Execute static fields & static blocks in source order with `this = classCtor`.
        for (elem_idx, elem) in static_inits {
            match self.ast.class_element_data(elem) {
                ClassElementData::PropertyDefinition(pd) => {
                    let key_reg = computed_field_keys.get(&elem_idx).map(|key_var| {
                        let key_reg = self.cur_mut().alloc_reg();
                        self.emit_load_lexical_var(key_reg, key_var);
                        key_reg
                    });
                    let val_reg = self.cur_mut().alloc_reg();
                    if let Some(init_expr) = pd.value(self.ast) {
                        // Evaluate initializer with `this = dst` via helper closure.
                        let sinit_id = self.reserve_proto();
                        let sname = self.intern_str("<static_field>");
                        self.push_builder(sname, 0, false, false, false)
                            .is_field_init = true;
                        let r = self.cur_mut().alloc_reg();
                        // Load a computed key inside the helper, so that NamedEvaluation names
                        // the value before its body (for example, class static blocks) runs.
                        let inner_key_reg = match computed_field_keys.get(&elem_idx) {
                            Some(key_var) if self.anonymous_fn_def(init_expr).is_some() => {
                                let inner_key_reg = self.cur_mut().alloc_reg();
                                self.emit_load_lexical_var(inner_key_reg, key_var);
                                Some(inner_key_reg)
                            }
                            _ => None,
                        };
                        let fn_name = self.field_fn_name(pd, inner_key_reg);
                        self.compile_named_expr_into(init_expr, r, fn_name)?;
                        self.cur_mut().emit(Instr::Return { val: r });
                        let proto = self.pop_builder();
                        self.functions[sinit_id as usize] = proto;
                        let fn_reg = self.cur_mut().alloc_reg();
                        self.cur_mut().emit(Instr::MakeClosure {
                            dst: fn_reg,
                            proto_id: sinit_id,
                        });
                        self.cur_mut().emit(Instr::SetHomeObject {
                            func: fn_reg,
                            home: static_home,
                        });
                        self.cur_mut().emit(Instr::CallWithThis {
                            dst: val_reg,
                            callee: fn_reg,
                            this_reg: static_home,
                            args_start: 0,
                            argc: 0,
                        });
                    } else {
                        self.cur_mut().emit(Instr::LoadUndef { dst: val_reg });
                    }
                    if let Some((value_inits, _)) = field_dec_cells.get(&elem_idx) {
                        self.emit_run_decorator_initializers(
                            value_inits,
                            static_home,
                            Some(val_reg),
                        );
                    }
                    if let Some((brand_var, slot)) = accessor_storage.get(&elem_idx) {
                        self.emit_define_private_slot(static_home, brand_var, *slot, val_reg, 0);
                    } else if !pd.computed(self.ast)
                        && let Some(pname) = self.private_key_name(pd.key(self.ast))
                    {
                        self.emit_define_private(static_home, pname, val_reg, 0);
                    } else if let Some(key_reg) = key_reg {
                        self.cur_mut().emit(Instr::DefineDataProp {
                            obj: static_home,
                            key: key_reg,
                            val: val_reg,
                        });
                    } else if let Some(fname) = self.static_property_key_name(pd.key(self.ast)) {
                        let key_id = self.intern_cow(fname);
                        self.cur_mut().emit(Instr::DefineOwnProp {
                            obj: static_home,
                            key: key_id,
                            val: val_reg,
                        });
                    }
                    if let Some((_, extra_inits)) = field_dec_cells.get(&elem_idx) {
                        self.emit_run_decorator_initializers(extra_inits, static_home, None);
                    }
                }
                ClassElementData::StaticBlock(sb) => {
                    let sb_id = self.reserve_proto();
                    let sb_name = self.intern_str("<static_block>");
                    self.push_builder(sb_name, 0, false, false, false);
                    self.hoist_var_declarations(sb.body(self.ast));
                    self.instantiate_block_declarations(sb.body(self.ast))?;
                    for id in sb.body(self.ast).iter() {
                        let s = self.ast.get_node_in_sub_range(id);
                        self.compile_stmt(s)?;
                    }
                    self.emit_using_scope_exit(0);
                    let undef = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::LoadUndef { dst: undef });
                    self.cur_mut().emit(Instr::Return { val: undef });
                    let proto = self.pop_builder();
                    self.functions[sb_id as usize] = proto;
                    let fn_reg = self.cur_mut().alloc_reg();
                    let ignored = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::MakeClosure {
                        dst: fn_reg,
                        proto_id: sb_id,
                    });
                    self.cur_mut().emit(Instr::SetHomeObject {
                        func: fn_reg,
                        home: static_home,
                    });
                    self.cur_mut().emit(Instr::CallWithThis {
                        dst: ignored,
                        callee: fn_reg,
                        this_reg: static_home,
                        args_start: 0,
                        argc: 0,
                    });
                }
                _ => {}
            }
            self.cur_mut().next_reg = proto_reg + 1;
        }

        // The initializers that class decorators add run after the static elements.
        if let Some(inits_reg) = class_inits_reg {
            self.emit_run_initializers_reg(inits_reg, dst, None);
        }

        // The exports of the declaration see the class only after its static initializers
        // ran: a read of an export during them, through a circular import, is still in its
        // temporal dead zone.
        if bind_decl
            && is_module_top
            && decl_storage.is_some()
            && let Some(cname) = name
        {
            self.emit_live_export_sync(cname, dst);
        }

        if has_private_members {
            self.cold_mut().private_scopes.pop();
        }
        if entered_class_scope {
            self.leave_scope();
        }
        self.cur_mut().next_reg = save;
        Ok(name)
    }

    /// Returns the decorators of the class element `elem`, or `None` when it has none.
    fn element_decorators(&self, elem: ClassElement<B>) -> Option<SubRange<Decorator<B>>> {
        let decorators = match self.ast.class_element_data(elem) {
            ClassElementData::MethodDefinition(md) => md.decorators(self.ast),
            ClassElementData::PropertyDefinition(pd) => pd.decorators(self.ast),
            _ => return None,
        };
        (!decorators.is_empty()).then_some(decorators)
    }

    /// Returns whether `elem` is a method, getter, or setter with decorators whose
    /// `static` modifier is `is_static`.
    fn is_decorated_method(&self, elem: ClassElement<B>, is_static: bool) -> bool {
        matches!(
            self.ast.class_element_data(elem),
            ClassElementData::MethodDefinition(md)
                if md.r#static(self.ast) == is_static
                    && md.kind(self.ast) != MethodDefinitionKind::Constructor
                    && !md.decorators(self.ast).is_empty()
        )
    }

    /// Rejects decorators on a constructor, which are an early error.
    fn check_decorated_elements(&self, cls: Class<B>) -> CompileResult {
        for id in cls.body(self.ast).body(self.ast).iter() {
            let elem = self.ast.get_node_in_sub_range(id);
            if let ClassElementData::MethodDefinition(md) = self.ast.class_element_data(elem)
                && md.kind(self.ast) == MethodDefinitionKind::Constructor
                && !md.decorators(self.ast).is_empty()
            {
                return Err(CompileFailure::error(
                    "Decorators cannot decorate a constructor",
                ));
            }
        }
        Ok(())
    }

    /// Writes a new empty array to a new register and returns the register.
    fn emit_new_empty_array(&mut self) -> u16 {
        let dst = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::NewArray {
            dst,
            start: 0,
            count: 0,
        });
        dst
    }

    /// Declares a synthetic binding that closures capture, and returns its name.
    fn declare_synth_cell(&mut self, prefix: &str) -> String {
        let synth_id = self.next_synth_id;
        self.next_synth_id += 1;
        let var = format!("<{prefix}:{synth_id}>");
        self.cur_mut()
            .declare_local_with_const(Cow::Owned(var.clone()), true, true);
        var
    }

    /// Creates the cell of the binding `var` that `declare_synth_cell` declared. A closure
    /// that captures the binding after this call shares the cell with the later
    /// `store_synth_cell` calls.
    fn create_synth_cell(&mut self, var: &str) {
        let Some(VarStorage::LocalCell(slot)) = self.cur().lookup_local(var) else {
            unreachable!("synthetic binding is a local cell")
        };
        self.cur_mut().emit(Instr::ReboxLocalCell { slot });
    }

    /// Stores `src` in the cell of the binding `var` that `create_synth_cell` created.
    fn store_synth_cell(&mut self, var: &str, src: u16) {
        let Some(VarStorage::LocalCell(slot)) = self.cur().lookup_local(var) else {
            unreachable!("synthetic binding is a local cell")
        };
        self.cur_mut().emit(Instr::SetLocalCell { slot, src });
    }

    /// Returns a register with the property key of a class element: its precomputed key,
    /// or its key evaluated to a property key.
    fn emit_element_key(
        &mut self,
        key: PropertyKey<B>,
        precomputed: Option<u16>,
    ) -> CompileResult<u16> {
        if let Some(reg) = precomputed {
            return Ok(reg);
        }
        let reg = self.cur_mut().alloc_reg();
        self.compile_element_key_into(key, reg)?;
        Ok(reg)
    }

    /// Evaluates the key of a class element to a property key in `dst`. The key of a private
    /// element is its description, such as `"#x"`.
    fn compile_element_key_into(&mut self, key: PropertyKey<B>, dst: u16) -> CompileResult {
        if let Some(pname) = self.private_key_name(key) {
            let sid = self.intern_cow(Cow::Owned(format!("#{pname}")));
            let idx = self.add_const(ConstValue::Str(sid));
            self.cur_mut().emit(Instr::LoadConst { dst, idx });
            return Ok(());
        }
        self.compile_property_key_expr(key, dst)?;
        self.cur_mut().emit(Instr::ToPropKey { dst, src: dst });
        Ok(())
    }

    /// Compiles the functions of the `access` object for the decorators of the element `key`,
    /// or returns `None` when the element is not private. `kind` is the kind of its
    /// decorators.
    fn compile_private_access(
        &mut self,
        key: PropertyKey<B>,
        computed: bool,
        kind: u16,
    ) -> CompileResult<Option<PrivateAccess>> {
        let Some(pname) = self.private_key_name(key).filter(|_| !computed) else {
            return Ok(None);
        };
        let kind = kind & !DECORATOR_FLAG_STATIC;
        let has = self.begin_private_access_fn("has", 1);
        let result = self.cur_mut().alloc_reg();
        self.emit_has_private(result, 0, pname)?;
        self.end_private_access_fn(has, result);
        let get = if kind == DECORATOR_KIND_SETTER {
            None
        } else {
            let get = self.begin_private_access_fn("get", 1);
            let result = self.cur_mut().alloc_reg();
            self.emit_get_private(result, 0, pname)?;
            self.end_private_access_fn(get, result);
            Some(get)
        };
        let set = if matches!(kind, DECORATOR_KIND_METHOD | DECORATOR_KIND_GETTER) {
            None
        } else {
            let set = self.begin_private_access_fn("set", 2);
            self.emit_set_private(0, pname, 1)?;
            let result = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::LoadUndef { dst: result });
            self.end_private_access_fn(set, result);
            Some(set)
        };
        Ok(Some(PrivateAccess { has, get, set }))
    }

    fn begin_private_access_fn(&mut self, name: &'a str, arity: u16) -> u32 {
        let proto_id = self.reserve_proto();
        let name = self.intern_str(name);
        self.push_builder(name, arity, false, false, false);
        proto_id
    }

    fn end_private_access_fn(&mut self, proto_id: u32, result: u16) {
        self.cur_mut().emit(Instr::Return { val: result });
        let mut proto = self.pop_builder();
        proto.is_method = true;
        self.functions[proto_id as usize] = proto;
    }

    /// Creates in `ctx` the context object that a decorator of `target` receives.
    fn emit_new_decorator_context(&mut self, ctx: u16, target: DecoratorTarget) {
        self.cur_mut().emit(Instr::NewDecoratorContext {
            dst: ctx,
            name: target.name_reg,
            inits: target.inits_reg,
            kind: target.kind,
        });
        let Some(PrivateAccess { has, get, set }) = target.private_access else {
            return;
        };
        // The instruction describes a public element. Replace the two properties that differ.
        let save = self.cur().next_reg;
        let access = self.cur_mut().alloc_reg();
        let value = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::NewObject {
            dst: access,
            cap: 3,
        });
        for (name, proto_id) in [("has", Some(has)), ("get", get), ("set", set)] {
            if let Some(proto_id) = proto_id {
                self.cur_mut().emit(Instr::MakeClosure {
                    dst: value,
                    proto_id,
                });
                let key = self.intern_str(name);
                self.cur_mut().emit(Instr::DefineOwnProp {
                    obj: access,
                    key,
                    val: value,
                });
            }
        }
        let access_key = self.intern_str("access");
        self.cur_mut().emit(Instr::DefineOwnProp {
            obj: ctx,
            key: access_key,
            val: access,
        });
        self.cur_mut().emit(Instr::LoadTrue { dst: value });
        let private_key = self.intern_str("private");
        self.cur_mut().emit(Instr::DefineOwnProp {
            obj: ctx,
            key: private_key,
            val: value,
        });
        self.cur_mut().next_reg = save;
    }

    /// Evaluates the expression of a decorator and returns the registers of the decorator
    /// and of its receiver. A decorator written as a member expression (`@obj.dec`) keeps
    /// `obj` as its receiver; any other decorator has the receiver `undefined`. The parser
    /// drops parentheses, so a parenthesized member expression keeps its receiver too.
    fn compile_decorator_expr(&mut self, expr: Expr<B>) -> CompileResult<(u16, u16)> {
        let this_reg = self.cur_mut().alloc_reg();
        let dec_reg = self.cur_mut().alloc_reg();
        if let ExprData::MemberExpression(mem) = self.ast.expr_data(expr) {
            self.compile_member_callee(mem, this_reg, dec_reg)?;
        } else {
            self.cur_mut().emit(Instr::LoadUndef { dst: this_reg });
            self.compile_expr_into(expr, dec_reg)?;
        }
        Ok((dec_reg, this_reg))
    }

    /// Calls each decorator in `dec_regs` (the registers of a decorator and of its
    /// receiver), last first, with the value in `value_reg` and a
    /// new context object for `target`. A function that a decorator returns
    /// replaces `value_reg`, or is appended to the array in `collect_into`. The decorator
    /// has to return `undefined` or a function.
    fn emit_apply_decorators(
        &mut self,
        dec_regs: &[(u16, u16)],
        target: DecoratorTarget,
        value_reg: u16,
        collect_into: Option<u16>,
    ) {
        for &(dec_reg, dec_this) in dec_regs.iter().rev() {
            let save = self.cur().next_reg;
            let ctx = self.cur_mut().alloc_reg();
            self.emit_new_decorator_context(ctx, target);
            let args = self.cur_mut().alloc_regs(2);
            self.cur_mut().emit(Instr::Move {
                dst: args,
                src: value_reg,
            });
            self.cur_mut().emit(Instr::Move {
                dst: args + 1,
                src: ctx,
            });
            let res = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::CallWithThis {
                dst: res,
                callee: dec_reg,
                this_reg: dec_this,
                args_start: args,
                argc: 2,
            });
            self.cur_mut().emit(Instr::CloseDecoratorContext { ctx });
            self.emit_take_function_result(res, value_reg, collect_into);
            self.cur_mut().next_reg = save;
        }
    }

    /// When the register `res` does not hold `undefined`, requires that it holds a function
    /// and moves it to `dst`, or appends it to the array in `collect_into`.
    fn emit_take_function_result(&mut self, res: u16, dst: u16, collect_into: Option<u16>) {
        let undef = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::LoadUndef { dst: undef });
        let is_undef = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::StrictEq {
            dst: is_undef,
            lhs: res,
            rhs: undef,
        });
        let skip = self.cur_mut().emit(Instr::JumpIfTrue {
            cond: is_undef,
            target: 0,
        });
        let ty = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::TypeOf { dst: ty, src: res });
        let function = self.emit_str_const("function");
        let is_fn = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::StrictEq {
            dst: is_fn,
            lhs: ty,
            rhs: function,
        });
        let ok = self.cur_mut().emit(Instr::JumpIfTrue {
            cond: is_fn,
            target: 0,
        });
        let msg = self.intern_str("A decorator must return a function or undefined");
        self.cur_mut().emit(Instr::ThrowTypeError { msg });
        let ok_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(ok, ok_pc);
        match collect_into {
            Some(arr) => self.cur_mut().emit(Instr::ArrayPush { arr, val: res }),
            None => self.cur_mut().emit(Instr::Move { dst, src: res }),
        };
        let done_pc = self.cur().current_pc();
        self.cur_mut().patch_jump(skip, done_pc);
    }

    /// Writes the string `text` to a new register and returns the register.
    fn emit_str_const(&mut self, text: &'a str) -> u16 {
        let dst = self.cur_mut().alloc_reg();
        let sid = self.intern_str(text);
        let idx = self.add_const(ConstValue::Str(sid));
        self.cur_mut().emit(Instr::LoadConst { dst, idx });
        dst
    }

    /// Returns a register with the property key of the field `pd`: its computed key
    /// from the binding `key_var`, or its key evaluated to a property key.
    fn emit_field_key(
        &mut self,
        pd: PropertyDefinition<B>,
        key_var: Option<&String>,
    ) -> CompileResult<u16> {
        let key_reg = self.cur_mut().alloc_reg();
        match key_var {
            Some(var) => self.emit_load_lexical_var(key_reg, var),
            None => {
                self.compile_element_key_into(pd.key(self.ast), key_reg)?;
            }
        }
        Ok(key_reg)
    }

    /// Returns whether `pd` is an `accessor` field that defines a getter and a setter over a
    /// separate private slot. An `accessor` field with a private key and no decorators stays
    /// a private field, because no code can observe the difference.
    fn has_accessor_slot(&self, pd: PropertyDefinition<B>) -> bool {
        pd.accessor(self.ast)
            && (pd.computed(self.ast)
                || self.private_key_name(pd.key(self.ast)).is_none()
                || !pd.decorators(self.ast).is_empty())
    }

    /// Creates in `fn_reg` the getter or setter of the `accessor` field `pd`. The function
    /// reads or writes the private slot `slot` of the brand in the binding `brand_var`,
    /// where the field keeps its value. The register `key_reg` holds the property key.
    fn emit_accessor_fn(
        &mut self,
        fn_reg: u16,
        pd: PropertyDefinition<B>,
        is_setter: bool,
        key_reg: u16,
        brand_var: &str,
        slot: u32,
    ) {
        let prefix = if is_setter { "set " } else { "get " };
        let static_name = self.property_fn_name(pd.key(self.ast), pd.computed(self.ast), prefix);
        let name_str = match &static_name {
            Some(name) => self.intern_cow(name.clone()),
            None => self.intern_str(""),
        };
        let proto_id = self.reserve_proto();
        self.push_builder(name_str, u16::from(is_setter), false, false, false);
        let this_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::LoadThis { dst: this_reg });
        let brand = self.cur_mut().alloc_reg();
        self.emit_load_lexical_var(brand, brand_var);
        let result = self.cur_mut().alloc_reg();
        if is_setter {
            self.cur_mut().emit(Instr::SetPrivate {
                obj: this_reg,
                brand,
                slot_id: slot,
                val: 0,
            });
            self.cur_mut().emit(Instr::LoadUndef { dst: result });
        } else {
            self.cur_mut().emit(Instr::GetPrivate {
                dst: result,
                obj: this_reg,
                brand,
                slot_id: slot,
            });
        }
        self.cur_mut().emit(Instr::Return { val: result });
        let mut proto = self.pop_builder();
        proto.is_method = true;
        self.functions[proto_id as usize] = proto;
        self.cur_mut().emit(Instr::MakeClosure {
            dst: fn_reg,
            proto_id,
        });
        if static_name.is_none() {
            self.cur_mut().emit(Instr::SetFunctionName {
                func: fn_reg,
                key: key_reg,
                prefix: if is_setter {
                    FN_NAME_PREFIX_SET
                } else {
                    FN_NAME_PREFIX_GET
                },
            });
        }
    }

    /// Applies the decorators of the `accessor` field `pd` while the class is defined.
    /// `accessor_regs` holds the registers of its getter and setter, which the decorators
    /// can replace. The initializers that they return, and that `addInitializer` adds, go
    /// to the lists in the bindings `cells`, which the field definition runs.
    fn emit_decorate_accessor(
        &mut self,
        pd: PropertyDefinition<B>,
        dec_regs: &[(u16, u16)],
        cells: &(String, String),
        key_var: Option<&String>,
        (get_reg, set_reg): (u16, u16),
    ) -> CompileResult {
        let name_reg = self.emit_field_key(pd, key_var)?;
        let value_inits = self.emit_new_empty_array();
        self.store_synth_cell(&cells.0, value_inits);
        let extra_inits = self.emit_new_empty_array();
        self.store_synth_cell(&cells.1, extra_inits);
        let kind = DECORATOR_KIND_ACCESSOR
            | if pd.r#static(self.ast) {
                DECORATOR_FLAG_STATIC
            } else {
                0
            };
        let target = DecoratorTarget {
            kind,
            name_reg,
            inits_reg: extra_inits,
            private_access: self.compile_private_access(
                pd.key(self.ast),
                pd.computed(self.ast),
                kind,
            )?,
        };
        let get_key = self.intern_str("get");
        let set_key = self.intern_str("set");
        let init_key = self.intern_str("init");
        for &(dec_reg, dec_this) in dec_regs.iter().rev() {
            let save = self.cur().next_reg;
            let ctx = self.cur_mut().alloc_reg();
            self.emit_new_decorator_context(ctx, target);
            let value = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::NewObject { dst: value, cap: 2 });
            self.cur_mut().emit(Instr::DefineOwnProp {
                obj: value,
                key: get_key,
                val: get_reg,
            });
            self.cur_mut().emit(Instr::DefineOwnProp {
                obj: value,
                key: set_key,
                val: set_reg,
            });
            let args = self.cur_mut().alloc_regs(2);
            self.cur_mut().emit(Instr::Move {
                dst: args,
                src: value,
            });
            self.cur_mut().emit(Instr::Move {
                dst: args + 1,
                src: ctx,
            });
            let res = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::CallWithThis {
                dst: res,
                callee: dec_reg,
                this_reg: dec_this,
                args_start: args,
                argc: 2,
            });
            self.cur_mut().emit(Instr::CloseDecoratorContext { ctx });
            // A decorator returns `undefined` or an object with the optional functions
            // `get`, `set`, and `init`.
            let undef = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::LoadUndef { dst: undef });
            let is_undef = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::StrictEq {
                dst: is_undef,
                lhs: res,
                rhs: undef,
            });
            let skip = self.cur_mut().emit(Instr::JumpIfTrue {
                cond: is_undef,
                target: 0,
            });
            let ty = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::TypeOf { dst: ty, src: res });
            let object = self.emit_str_const("object");
            let function = self.emit_str_const("function");
            let is_object = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::StrictEq {
                dst: is_object,
                lhs: ty,
                rhs: object,
            });
            let ok_object = self.cur_mut().emit(Instr::JumpIfTrue {
                cond: is_object,
                target: 0,
            });
            let is_fn = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::StrictEq {
                dst: is_fn,
                lhs: ty,
                rhs: function,
            });
            let ok_fn = self.cur_mut().emit(Instr::JumpIfTrue {
                cond: is_fn,
                target: 0,
            });
            let msg = self.intern_str("A decorator must return an object or undefined");
            self.cur_mut().emit(Instr::ThrowTypeError { msg });
            let ok_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(ok_object, ok_pc);
            self.cur_mut().patch_jump(ok_fn, ok_pc);
            for (key, dst, collect_into) in [
                (get_key, get_reg, None),
                (set_key, set_reg, None),
                (init_key, 0, Some(value_inits)),
            ] {
                let save = self.cur().next_reg;
                let member = self.cur_mut().alloc_reg();
                let ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(Instr::GetProp {
                    dst: member,
                    obj: res,
                    key,
                    ic,
                });
                self.emit_take_function_result(member, dst, collect_into);
                self.cur_mut().next_reg = save;
            }
            let done_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(skip, done_pc);
            self.cur_mut().next_reg = save;
        }
        Ok(())
    }

    /// Applies the decorators of the field `pd` while the class is defined. The
    /// initializers that they return, and that `addInitializer` adds, go to the lists in
    /// the bindings `cells`, which the field definition runs.
    fn emit_decorate_field(
        &mut self,
        pd: PropertyDefinition<B>,
        dec_regs: &[(u16, u16)],
        cells: &(String, String),
        key_var: Option<&String>,
    ) -> CompileResult {
        let name_reg = self.emit_field_key(pd, key_var)?;
        let value_inits = self.emit_new_empty_array();
        self.store_synth_cell(&cells.0, value_inits);
        let extra_inits = self.emit_new_empty_array();
        self.store_synth_cell(&cells.1, extra_inits);
        let undef = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::LoadUndef { dst: undef });
        let kind = DECORATOR_KIND_FIELD
            | if pd.r#static(self.ast) {
                DECORATOR_FLAG_STATIC
            } else {
                0
            };
        let target = DecoratorTarget {
            kind,
            name_reg,
            inits_reg: extra_inits,
            private_access: self.compile_private_access(
                pd.key(self.ast),
                pd.computed(self.ast),
                kind,
            )?,
        };
        self.emit_apply_decorators(dec_regs, target, undef, Some(value_inits));
        Ok(())
    }

    /// Runs the functions in the list that the binding `var` holds (`RunInitializers`).
    fn emit_run_decorator_initializers(&mut self, var: &str, this_reg: u16, val: Option<u16>) {
        let save = self.cur().next_reg;
        let list = self.cur_mut().alloc_reg();
        self.emit_load_lexical_var(list, var);
        self.emit_run_initializers_reg(list, this_reg, val);
        self.cur_mut().next_reg = save;
    }

    /// Runs the functions in the list in `list` with `this_reg` as `this`. With `val`, each
    /// call receives that value and the register takes the result (the initializers that
    /// field decorators return).
    fn emit_run_initializers_reg(&mut self, list: u16, this_reg: u16, val: Option<u16>) {
        let save = self.cur().next_reg;
        let (val, chain) = match val {
            Some(val) => (val, 1),
            None => {
                let val = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::LoadUndef { dst: val });
                (val, 0)
            }
        };
        self.cur_mut().emit(Instr::RunInitializers {
            list,
            this_reg,
            val,
            chain,
        });
        self.cur_mut().next_reg = save;
    }

    /// Creates the closure of the method, getter, or setter `md` in `fn_reg`, and sets its
    /// name and home object (`dst` for a static method, `proto_reg` otherwise).
    fn emit_method_closure(
        &mut self,
        fn_reg: u16,
        md: MethodDefinition<B>,
        is_static: bool,
        computed_key: Option<u16>,
        dst: u16,
        proto_reg: u16,
    ) -> CompileResult {
        let home = if is_static { dst } else { proto_reg };
        let mname = self.method_fn_name(md);
        let method_proto = self.compile_function_into(md.value(self.ast), None, false, mname)?;
        self.functions[method_proto as usize].is_method = true;
        self.set_function_source(method_proto, self.method_source_span(md));
        self.cur_mut().emit(Instr::MakeClosure {
            dst: fn_reg,
            proto_id: method_proto,
        });
        self.emit_set_method_name(fn_reg, md, computed_key);
        self.cur_mut()
            .emit(Instr::SetHomeObject { func: fn_reg, home });
        Ok(())
    }

    fn emit_install_class_method(
        &mut self,
        target_obj: u16,
        fn_reg: u16,
        md: MethodDefinition<B>,
        precomputed_key: Option<u16>,
    ) -> CompileResult {
        let key_reg = if let Some(kreg) = precomputed_key {
            kreg
        } else {
            let key_reg = self.cur_mut().alloc_reg();
            if !md.computed(self.ast)
                && let Some(mname) = self.static_property_key_name(md.key(self.ast))
            {
                let sid = self.intern_cow(mname);
                let cid = self.add_const(ConstValue::Str(sid));
                self.cur_mut().emit(Instr::LoadConst {
                    dst: key_reg,
                    idx: cid,
                });
            } else {
                self.compile_property_key_expr(md.key(self.ast), key_reg)?;
                self.cur_mut().emit(Instr::ToPropKey {
                    dst: key_reg,
                    src: key_reg,
                });
            }
            key_reg
        };
        let kind = match md.kind(self.ast) {
            MethodDefinitionKind::Get => METHOD_KIND_GET,
            MethodDefinitionKind::Set => METHOD_KIND_SET,
            _ => METHOD_KIND_METHOD,
        };
        self.cur_mut().emit(Instr::DefineMethod {
            obj: target_obj,
            key: key_reg,
            func: fn_reg,
            kind,
        });
        Ok(())
    }

    /// Returns the function or class definition that `expr` denotes when `expr` is an
    /// anonymous function definition (ECMA-262 IsAnonymousFunctionDefinition).
    ///
    /// Parentheses are transparent, so `(function () {})` qualifies, but a comma
    /// expression such as `(0, function () {})` does not.
    fn anonymous_fn_def(&self, expr: Expr<B>) -> Option<Expr<B>> {
        match self.ast.expr_data(expr) {
            ExprData::ParenthesizedExpression(p) => self.anonymous_fn_def(p.expression(self.ast)),
            ExprData::Function(func) if func.id(self.ast).is_none() => Some(expr),
            ExprData::ArrowFunctionExpression(_) => Some(expr),
            ExprData::Class(cls) if cls.id(self.ast).is_none() => Some(expr),
            _ => None,
        }
    }

    /// Compiles `expr` into `dst`, naming it `name` when it is an anonymous function
    /// definition (ECMA-262 NamedEvaluation).
    fn compile_named_expr_into(
        &mut self,
        expr: Expr<B>,
        dst: u16,
        name: Option<FnName<'a>>,
    ) -> CompileResult {
        let (Some(name), Some(def)) = (name, self.anonymous_fn_def(expr)) else {
            return self.compile_expr_into(expr, dst);
        };
        let static_name = match &name {
            FnName::Static(n) => Some(n.clone()),
            FnName::Key { .. } => None,
        };
        let proto_id = match self.ast.expr_data(def) {
            ExprData::Function(func) => {
                self.compile_function_into(func, None, false, static_name)?
            }
            ExprData::ArrowFunctionExpression(arrow) => {
                self.compile_arrow_into(arrow, static_name)?
            }
            ExprData::Class(cls) => {
                self.compile_class_into(cls, dst, false, Some(name))?;
                return Ok(());
            }
            _ => unreachable!("anonymous_fn_def returns only function and class definitions"),
        };
        self.cur_mut().emit(Instr::MakeClosure { dst, proto_id });
        if let FnName::Key { reg, prefix } = name {
            self.cur_mut().emit(Instr::SetFunctionName {
                func: dst,
                key: reg,
                prefix,
            });
        }
        Ok(())
    }

    /// Returns the name for an anonymous function that is the default value of the
    /// destructuring target `target`, which names it only when it is a plain identifier.
    fn binding_target_fn_name(&self, target: BindingPattern<B>) -> Option<FnName<'a>> {
        let name = match self.ast.binding_pattern_data(target) {
            BindingPatternData::BindingIdentifier(ident) => ident.name(self.ast),
            BindingPatternData::SimpleAssignmentTarget(simple) => {
                match self.ast.simple_assignment_target_data(simple) {
                    SimpleAssignmentTargetData::IdentifierReference(ident) => ident.name(self.ast),
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(FnName::Static(Cow::Borrowed(self.ast.get_utf8(name))))
    }

    /// Returns the compile-time name of the method, getter, or setter `md`, or `None`
    /// when its key is computed.
    fn method_fn_name(&self, md: MethodDefinition<B>) -> Option<Cow<'a, str>> {
        let prefix = match md.kind(self.ast) {
            MethodDefinitionKind::Get => "get ",
            MethodDefinitionKind::Set => "set ",
            _ => "",
        };
        self.property_fn_name(md.key(self.ast), md.computed(self.ast), prefix)
    }

    /// Returns the compile-time function name for the property key `key` with `prefix`,
    /// or `None` when the key is computed.
    fn property_fn_name(
        &self,
        key: PropertyKey<B>,
        computed: bool,
        prefix: &str,
    ) -> Option<Cow<'a, str>> {
        if computed {
            return None;
        }
        let base = match self.private_key_name(key) {
            Some(pname) => Cow::Owned(format!("#{pname}")),
            None => self.static_property_key_name(key)?,
        };
        Some(if prefix.is_empty() {
            base
        } else {
            Cow::Owned(format!("{prefix}{base}"))
        })
    }

    /// Returns the name for an anonymous function that initializes the class field `pd`,
    /// whose computed key, if any, is in `key_reg`.
    fn field_fn_name(&self, pd: PropertyDefinition<B>, key_reg: Option<u16>) -> Option<FnName<'a>> {
        if let Some(reg) = key_reg {
            return Some(FnName::Key {
                reg,
                prefix: FN_NAME_PREFIX_NONE,
            });
        }
        self.property_fn_name(pd.key(self.ast), pd.computed(self.ast), "")
            .map(FnName::Static)
    }

    /// Names the method closure in `fn_reg` by its computed key in `key_reg`.
    fn emit_set_method_name(&mut self, fn_reg: u16, md: MethodDefinition<B>, key_reg: Option<u16>) {
        let Some(key) = key_reg else {
            return;
        };
        let prefix = match md.kind(self.ast) {
            MethodDefinitionKind::Get => FN_NAME_PREFIX_GET,
            MethodDefinitionKind::Set => FN_NAME_PREFIX_SET,
            _ => FN_NAME_PREFIX_NONE,
        };
        self.cur_mut().emit(Instr::SetFunctionName {
            func: fn_reg,
            key,
            prefix,
        });
    }

    fn private_key_name(&self, key: PropertyKey<B>) -> Option<&'a str> {
        if let PropertyKeyData::Expr(e) = self.ast.property_key_data(key)
            && let ExprData::PrivateIdentifier(pi) = self.ast.expr_data(e)
        {
            return Some(self.ast.get_utf8(pi.name(self.ast)));
        }
        None
    }

    fn compile_expr_into(&mut self, expr: Expr<B>, dst: u16) -> CompileResult {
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
                    .ok_or_else(|| CompileFailure::error("SyntaxError: Invalid BigInt literal"))?
                    .to_string();
                let str_id = self.intern_cow(Cow::Owned(val));
                let idx = self.add_const(ConstValue::BigInt(str_id));
                self.cur_mut().emit(Instr::LoadConst { dst, idx });
                Ok(())
            }
            ExprData::StringLiteral(s) => {
                let idx = self.string_literal_const(s);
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
                self.emit_load_this(dst);
                Ok(())
            }
            ExprData::IdentifierReference(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast));
                if name == "undefined"
                    && self.resolve_variable("undefined").is_none()
                    && !self.with_applies(name)
                {
                    self.cur_mut().emit(Instr::LoadUndef { dst });
                } else {
                    self.emit_param_tdz_throw(ident.node_id().into_raw(), name);
                    self.emit_load_var(dst, name);
                    if self.needs_tdz_check(ident.node_id().into_raw()) {
                        self.emit_check_tdz(dst, name);
                    }
                }
                Ok(())
            }
            ExprData::TemplateLiteral(tpl) => {
                let mut quasis_iter = tpl.quasis(self.ast).iter();
                let first_quasi = self
                    .ast
                    .get_node_in_sub_range(quasis_iter.next().expect("template quasi"));
                let first_text = self
                    .ast
                    .get_wtf8(first_quasi.cooked(self.ast))
                    .to_string_lossy();
                let first_sid = self.intern_cow(first_text);
                let first_cid = self.add_const(ConstValue::Str(first_sid));
                self.cur_mut().emit(Instr::LoadConst {
                    dst,
                    idx: first_cid,
                });

                let save = self.cur().next_reg;
                let tmp = self.cur_mut().alloc_reg();
                for eid in tpl.expressions(self.ast).iter() {
                    let e = self.ast.get_node_in_sub_range(eid);
                    self.compile_expr_into(e, tmp)?;
                    self.cur_mut().emit(Instr::ToString { dst: tmp, src: tmp });
                    self.cur_mut().emit(Instr::Add {
                        dst,
                        lhs: dst,
                        rhs: tmp,
                    });
                    let next_quasi = self
                        .ast
                        .get_node_in_sub_range(quasis_iter.next().expect("template quasi"));
                    let qtext = self
                        .ast
                        .get_wtf8(next_quasi.cooked(self.ast))
                        .to_string_lossy();
                    if !qtext.is_empty() {
                        let qsid = self.intern_cow(qtext);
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
                        self.compile_expr_for_effect(arg, tmp)?;
                        self.cur_mut().next_reg = save;
                        self.cur_mut().emit(Instr::LoadUndef { dst });
                        Ok(())
                    }
                    UnaryOperator::Delete => {
                        if self.is_fast() {
                            return Err(CompileFailure::Bail);
                        }
                        let mut arg = arg;
                        while let ExprData::ParenthesizedExpression(p) = self.ast.expr_data(arg) {
                            arg = p.expression(self.ast);
                        }
                        let chain =
                            if let ExprData::ChainExpression(chain) = self.ast.expr_data(arg) {
                                arg = chain.expression(self.ast);
                                true
                            } else {
                                false
                            };
                        if let ExprData::MemberExpression(mem) = self.ast.expr_data(arg)
                            && self.is_super_member(mem)
                        {
                            // ECMA-262 `delete`: evaluating the super property reference
                            // evaluates a computed key, but does not convert it.
                            self.emit_super_this_check();
                            let save = self.cur().next_reg;
                            if mem.computed(self.ast) {
                                let key_reg = self.cur_mut().alloc_reg();
                                self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                            }
                            let msg = self.intern_str("Unsupported reference to 'super'");
                            self.cur_mut().emit(Instr::ThrowReferenceError { msg });
                            self.cur_mut().next_reg = save;
                        } else if let ExprData::MemberExpression(mem) = self.ast.expr_data(arg) {
                            let save = self.cur().next_reg;
                            let obj_reg = self.cur_mut().alloc_reg();
                            let key_reg = self.cur_mut().alloc_reg();
                            let mut short_jumps = Vec::new();
                            if chain {
                                self.compile_chain_step(
                                    mem.object(self.ast),
                                    obj_reg,
                                    &mut short_jumps,
                                )?;
                                if mem.optional(self.ast) {
                                    short_jumps.push(self.cur_mut().emit(Instr::JumpIfNullish {
                                        val: obj_reg,
                                        target: 0,
                                    }));
                                }
                            } else {
                                self.compile_expr_into(mem.object(self.ast), obj_reg)?;
                            }
                            if mem.computed(self.ast) {
                                self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                            } else if let Some(name) =
                                self.static_property_key_name(mem.property(self.ast))
                            {
                                let sid = self.intern_cow(name);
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
                            self.finish_chain(short_jumps, Instr::LoadTrue { dst });
                            self.cur_mut().next_reg = save;
                        } else if let ExprData::IdentifierReference(ident) = self.ast.expr_data(arg)
                        {
                            let name = self.ast.get_utf8(ident.name(self.ast));
                            let save = self.cur().next_reg;
                            if let Some(base) = self.emit_resolve_with(name) {
                                let key_reg = self.cur_mut().alloc_reg();
                                self.emit_with_branch(
                                    base,
                                    |c| {
                                        let sid = c.intern_str(name);
                                        let cid = c.add_const(ConstValue::Str(sid));
                                        c.cur_mut().emit(Instr::LoadConst {
                                            dst: key_reg,
                                            idx: cid,
                                        });
                                        c.cur_mut().emit(Instr::DeleteElem {
                                            dst,
                                            obj: base,
                                            key: key_reg,
                                        });
                                        Ok(())
                                    },
                                    |c| {
                                        c.emit_delete_declarative_var(dst, name);
                                        Ok(())
                                    },
                                )?;
                                self.cur_mut().next_reg = save;
                            } else {
                                self.emit_delete_declarative_var(dst, name);
                            }
                        } else {
                            if chain {
                                self.compile_chain_root(arg, dst)?;
                            } else {
                                self.compile_expr_into(arg, dst)?;
                            }
                            self.cur_mut().emit(Instr::LoadTrue { dst });
                        }
                        Ok(())
                    }
                    UnaryOperator::Typeof => {
                        // Safe `typeof undeclaredVar` returns "undefined" instead of throwing.
                        if let ExprData::IdentifierReference(ident) = self.ast.expr_data(arg) {
                            let name = self.ast.get_utf8(ident.name(self.ast));
                            self.emit_param_tdz_throw(ident.node_id().into_raw(), name);
                            let save = self.cur().next_reg;
                            if let Some(base) = self.emit_resolve_with(name) {
                                let name_id = self.intern_str(name);
                                self.emit_with_branch(
                                    base,
                                    |c| {
                                        c.cur_mut().emit(Instr::GetWithBinding {
                                            dst,
                                            obj: base,
                                            name: name_id,
                                        });
                                        Ok(())
                                    },
                                    |c| {
                                        if c.resolve_variable(name).is_none()
                                            && !(name == "arguments"
                                                && !c.cur().is_arrow
                                                && !c.cur().is_top_level)
                                        {
                                            c.cur_mut().emit(Instr::GetGlobalOrUndef {
                                                dst,
                                                name: name_id,
                                            });
                                        } else {
                                            c.emit_load_declarative_var(dst, name);
                                            if c.needs_tdz_check(ident.node_id().into_raw()) {
                                                c.emit_check_tdz(dst, name);
                                            }
                                        }
                                        Ok(())
                                    },
                                )?;
                                self.cur_mut().next_reg = save;
                                self.cur_mut().emit(Instr::TypeOf { dst, src: dst });
                                return Ok(());
                            }
                            if self.resolve_variable(name).is_none()
                                && !self.has_imported_binding(name)
                                && !(name == "arguments"
                                    && !self.cur().is_arrow
                                    && !self.cur().is_top_level)
                            {
                                let name_id = self.intern_str(name);
                                self.cur_mut()
                                    .emit(Instr::GetGlobalOrUndef { dst, name: name_id });
                                self.cur_mut().emit(Instr::TypeOf { dst, src: dst });
                                return Ok(());
                            }
                        }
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
                        let save = self.cur().next_reg;
                        let src = self.compile_operand(arg)?;
                        let instr = match op {
                            UnaryOperator::Negate => Instr::Neg { dst, src },
                            UnaryOperator::Positive => Instr::ToNumber { dst, src },
                            UnaryOperator::LogicalNot => Instr::Not { dst, src },
                            UnaryOperator::BitwiseNot => Instr::BitNot { dst, src },
                            _ => unreachable!(),
                        };
                        self.cur_mut().emit(instr);
                        self.cur_mut().next_reg = save;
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
                let to_alt = self.compile_jump_if_false(cond.test(self.ast), 0)?;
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
                let exprs = seq.expressions(self.ast);
                let len = exprs.len();
                for (i, id) in exprs.iter().enumerate() {
                    let e = self.ast.get_node_in_sub_range(id);
                    if i + 1 == len {
                        self.compile_expr_into(e, dst)?;
                    } else {
                        let save = self.cur().next_reg;
                        let tmp = self.cur_mut().alloc_reg();
                        self.compile_expr_for_effect(e, tmp)?;
                        self.cur_mut().next_reg = save;
                    }
                }
                Ok(())
            }
            ExprData::UpdateExpression(upd) => self.compile_update(upd, dst, true),
            ExprData::AssignmentExpression(assign) => self.compile_assignment(assign, dst, true),
            ExprData::MemberExpression(mem) => self.compile_member_get(mem, dst),
            ExprData::ChainExpression(chain) => {
                self.compile_chain_root(chain.expression(self.ast), dst)
            }
            ExprData::MetaProperty(meta) => {
                let m = self.ast.get_utf8(meta.meta(self.ast).name(self.ast));
                let p = self.ast.get_utf8(meta.property(self.ast).name(self.ast));
                if m == "new" && p == "target" {
                    self.cur_mut().emit(Instr::LoadNewTarget { dst });
                    Ok(())
                } else if m == "import" && p == "meta" {
                    self.cur_mut().emit(Instr::LoadImportMeta { dst });
                    Ok(())
                } else {
                    self.cur_mut().emit(Instr::LoadUndef { dst });
                    Ok(())
                }
            }
            ExprData::ImportExpression(ie) => {
                let save = self.cur().next_reg;
                let spec = self.cur_mut().alloc_reg();
                let opts = self.cur_mut().alloc_reg();
                self.compile_expr_into(ie.source(self.ast), spec)?;
                if let Some(o) = ie.options(self.ast) {
                    self.compile_expr_into(o, opts)?;
                } else {
                    self.cur_mut().emit(Instr::LoadUndef { dst: opts });
                }
                let instr = match ie.phase(self.ast) {
                    Some(ImportPhase::Source) => Instr::DynamicImportSource { dst, spec, opts },
                    Some(ImportPhase::Defer) => Instr::DynamicImportDefer { dst, spec, opts },
                    None => Instr::DynamicImport { dst, spec, opts },
                };
                self.cur_mut().emit(instr);
                self.cur_mut().next_reg = save;
                Ok(())
            }
            ExprData::TaggedTemplateExpression(tagged) => self.compile_tagged_template(tagged, dst),
            ExprData::CallExpression(call) => self.compile_call(call, dst),
            ExprData::NewExpression(new_expr) => self.compile_new(new_expr, dst),
            ExprData::ArrayExpression(arr) => self.compile_array_literal(arr, dst),
            ExprData::ObjectExpression(obj) => self.compile_object_literal(obj, dst),
            ExprData::Function(func) => {
                let inner_binding = func.id(self.ast).and_then(|id| {
                    // Allocating a cell for an unused name would force otherwise
                    // native functions to fall back to the interpreter.
                    // Code of a direct eval call can use the name.
                    if !self.has_eval_ref
                        && let SemanticData::Full { semantic, .. } = &self.semantic
                        && let Some(symbol) = semantic.symbol_of(id.node_id().into_raw())
                        && semantic.uses(symbol).is_empty()
                    {
                        return None;
                    }
                    let name = self.ast.get_utf8(id.name(self.ast));
                    self.enter_scope();
                    Some(self.cur_mut().declare_binding(
                        Cow::Borrowed(name),
                        true,
                        BindingKind::FunctionName,
                    ))
                });
                let proto_id = self.compile_function_into(func, None, false, None)?;
                self.cur_mut().emit(Instr::MakeClosure { dst, proto_id });
                if let Some(binding) = inner_binding {
                    self.emit_store_storage(binding, dst);
                    self.leave_scope();
                }
                Ok(())
            }
            ExprData::ArrowFunctionExpression(arrow) => {
                let proto_id = self.compile_arrow_into(arrow, None)?;
                self.cur_mut().emit(Instr::MakeClosure { dst, proto_id });
                Ok(())
            }
            ExprData::Class(cls) => {
                self.compile_class_into(cls, dst, false, None)?;
                Ok(())
            }
            ExprData::YieldExpression(ye) => {
                let save = self.cur().next_reg;
                if ye.delegate(self.ast) {
                    self.compile_yield_star(ye.argument(self.ast), dst)?;
                } else {
                    let val_reg = self.cur_mut().alloc_reg();
                    if let Some(arg) = ye.argument(self.ast) {
                        self.compile_expr_into(arg, val_reg)?;
                    } else {
                        self.cur_mut().emit(Instr::LoadUndef { dst: val_reg });
                    }
                    if self.cur().is_async && self.cur().is_generator {
                        self.cur_mut().emit(Instr::Await {
                            dst: val_reg,
                            val: val_reg,
                        });
                    }
                    self.cur_mut().emit(Instr::Yield { dst, val: val_reg });
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            ExprData::AwaitExpression(ae) => {
                let save = self.cur().next_reg;
                let val_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(ae.argument(self.ast), val_reg)?;
                self.cur_mut().emit(Instr::Await { dst, val: val_reg });
                self.cur_mut().next_reg = save;
                Ok(())
            }
            ExprData::RegExpLiteral(re) => {
                let pat = self.ast.get_utf8(re.pattern(self.ast));
                let flg = self.ast.get_utf8(re.flags(self.ast));
                let start = self.ast.span(re.node_id()).start as usize + 1;
                if let Some(raw) = self.eval_pattern(start, pat) {
                    let literal = self.utf16_literal(raw.into_iter());
                    let pattern = self.add_const(literal);
                    let flags = self.intern_str(flg);
                    self.cur_mut().emit(Instr::NewRegExpUtf16 {
                        dst,
                        pattern,
                        flags,
                    });
                } else {
                    let pattern = self.intern_str(pat);
                    let flags = self.intern_str(flg);
                    self.cur_mut().emit(Instr::NewRegExp {
                        dst,
                        pattern,
                        flags,
                    });
                }
                Ok(())
            }
            _ => Err(CompileFailure::error(
                "Unsupported expression syntax in SJE v1",
            )),
        }
    }

    /// Returns `Some(imm)` if `expr` is a numeric literal (or negated numeric literal)
    /// representable as an exact `i16` integer (excluding `-0.0`).
    #[inline]
    fn expr_i16_literal(&self, mut expr: Expr<B>) -> Option<i16> {
        loop {
            match self.ast.expr_data(expr) {
                ExprData::ParenthesizedExpression(p) => expr = p.expression(self.ast),
                ExprData::NumericLiteral(n) => {
                    let v = n.value(self.ast);
                    let i = v as i32;
                    return if (i as f64) == v && !(i == 0 && v.is_sign_negative()) {
                        i16::try_from(i).ok()
                    } else {
                        None
                    };
                }
                ExprData::UnaryExpression(un) if un.operator(self.ast) == UnaryOperator::Negate => {
                    if let ExprData::NumericLiteral(n) = self.ast.expr_data(un.argument(self.ast)) {
                        let v = -n.value(self.ast);
                        let i = v as i32;
                        return if (i as f64) == v && !(i == 0 && v.is_sign_negative()) {
                            i16::try_from(i).ok()
                        } else {
                            None
                        };
                    }
                    return None;
                }
                _ => return None,
            }
        }
    }

    /// Compiles `cond` and emits a conditional jump to `target` when `cond` is falsy,
    /// returning the emitted jump PC for patching. Directly emits fused `LtJumpFalse`,
    /// `LeJumpFalse`, and `LtIntImmJumpFalse` for `<` and `<=` comparisons.
    fn compile_jump_if_false(&mut self, mut cond: Expr<B>, target: u32) -> CompileResult<usize> {
        while let ExprData::ParenthesizedExpression(p) = self.ast.expr_data(cond) {
            cond = p.expression(self.ast);
        }
        let save = self.cur().next_reg;
        let jump_pc = if let ExprData::BinaryExpression(bin) = self.ast.expr_data(cond) {
            let op = bin.operator(self.ast);
            if matches!(
                op,
                BinaryOperator::LessThan | BinaryOperator::LessThanOrEqual
            ) {
                let left_expr = bin.left(self.ast);
                let right_expr = bin.right(self.ast);
                if op == BinaryOperator::LessThan
                    && let Some(imm) = self.expr_i16_literal(right_expr)
                {
                    let lhs = self.compile_operand(left_expr)?;
                    self.cur_mut()
                        .emit(Instr::LtIntImmJumpFalse { lhs, imm, target })
                } else {
                    // A write to the local in the right operand, as in `if (a < (a = 2))`,
                    // must not change the left operand.
                    let lhs = self.compile_operand_kept(left_expr, |c| {
                        c.expr_may_write_local_reg(right_expr)
                    })?;
                    let rhs = self.compile_operand(right_expr)?;
                    let instr = if op == BinaryOperator::LessThan {
                        Instr::LtJumpFalse { lhs, rhs, target }
                    } else {
                        Instr::LeJumpFalse { lhs, rhs, target }
                    };
                    self.cur_mut().emit(instr)
                }
            } else {
                let cond_reg = self.compile_operand(cond)?;
                self.cur_mut().emit(Instr::JumpIfFalse {
                    cond: cond_reg,
                    target,
                })
            }
        } else {
            let cond_reg = self.compile_operand(cond)?;
            self.cur_mut().emit(Instr::JumpIfFalse {
                cond: cond_reg,
                target,
            })
        };
        self.cur_mut().next_reg = save;
        Ok(jump_pc)
    }

    fn compile_binary(&mut self, bin: BinaryExpression<B>, dst: u16) -> CompileResult {
        let op = bin.operator(self.ast);
        let left_expr = bin.left(self.ast);
        let right_expr = bin.right(self.ast);

        // Ergonomic brand check `#field in obj`
        if op == BinaryOperator::In
            && let ExprData::PrivateIdentifier(pi) = self.ast.expr_data(left_expr)
        {
            let pname = self.ast.get_utf8(pi.name(self.ast));
            let save = self.cur().next_reg;
            let rhs = self.compile_operand(right_expr)?;
            self.emit_has_private(dst, rhs, pname)?;
            self.cur_mut().next_reg = save;
            return Ok(());
        }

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

        if matches!(op, BinaryOperator::Add | BinaryOperator::Subtract)
            && let Some(imm) = self.expr_i16_literal(right_expr)
        {
            let save = self.cur().next_reg;
            let lhs = self.compile_operand(left_expr)?;
            let instr = if op == BinaryOperator::Add {
                Instr::AddIntImm { dst, lhs, imm }
            } else {
                Instr::SubIntImm { dst, lhs, imm }
            };
            self.cur_mut().emit(instr);
            self.cur_mut().next_reg = save;
            return Ok(());
        }

        let save = self.cur().next_reg;
        // A write to the local in the right operand, as in `a + a++`, must not change the
        // left operand.
        let lhs =
            self.compile_operand_kept(left_expr, |c| c.expr_may_write_local_reg(right_expr))?;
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
    ///
    /// A later write to the local changes the returned register. If more code runs before
    /// the caller reads the result, use [`Self::compile_operand_kept`] instead.
    fn compile_operand(&mut self, expr: Expr<B>) -> CompileResult<u16> {
        if let ExprData::IdentifierReference(ident) = self.ast.expr_data(expr) {
            let name = self.ast.get_utf8(ident.name(self.ast));
            self.emit_param_tdz_throw(ident.node_id().into_raw(), name);
            // A `with` object inside the binding's scope can shadow the local.
            if !self.with_applies(name)
                && let Some(VarStorage::LocalReg(r)) = self.cur().lookup_local(name)
            {
                if self.needs_tdz_check(ident.node_id().into_raw()) {
                    self.emit_check_tdz(r, name);
                }
                return Ok(r);
            }
        }
        let r = self.cur_mut().alloc_reg();
        self.compile_expr_into(expr, r)?;
        Ok(r)
    }

    /// Evaluates `expr` like [`Self::compile_operand`] for an operand that is read only after
    /// more code runs. When the result is the live register of a local and `later_may_write`
    /// reports that the later code can write a register-backed local, copies the value to a
    /// new register, so that the operand keeps the value that `expr` had.
    ///
    /// `later_may_write` runs only for a local register, so a temporary operand costs nothing.
    fn compile_operand_kept(
        &mut self,
        expr: Expr<B>,
        later_may_write: impl FnOnce(&Self) -> bool,
    ) -> CompileResult<u16> {
        let save = self.cur().next_reg;
        let r = self.compile_operand(expr)?;
        // `compile_operand` allocates a temporary at or above `save`, so a register below
        // `save` belongs to a local.
        if r >= save || !later_may_write(self) {
            return Ok(r);
        }
        let copy = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::Move { dst: copy, src: r });
        Ok(copy)
    }

    /// Returns `false` only when evaluating the property part of `mem` cannot write a
    /// register-backed local. A non-computed property evaluates no code.
    fn member_key_may_write_local_reg(&self, mem: MemberExpression<B>) -> bool {
        if !mem.computed(self.ast) {
            return false;
        }
        match self.ast.property_key_data(mem.property(self.ast)) {
            PropertyKeyData::Expr(e) => self.expr_may_write_local_reg(e),
            PropertyKeyData::IdentifierName(_) => true,
        }
    }

    /// Returns `false` only when evaluating `expr` cannot write a register-backed local.
    ///
    /// The check is conservative: expression kinds that it does not inspect return `true`.
    /// Nested functions are safe, because a local that a closure references is cell-backed.
    fn expr_may_write_local_reg(&self, mut expr: Expr<B>) -> bool {
        loop {
            match self.ast.expr_data(expr) {
                ExprData::NumericLiteral(_)
                | ExprData::StringLiteral(_)
                | ExprData::BooleanLiteral(_)
                | ExprData::NullLiteral(_)
                | ExprData::BigIntLiteral(_)
                | ExprData::RegExpLiteral(_)
                | ExprData::ThisExpression(_)
                | ExprData::IdentifierReference(_)
                | ExprData::Function(_)
                | ExprData::ArrowFunctionExpression(_) => return false,
                ExprData::ParenthesizedExpression(p) => expr = p.expression(self.ast),
                ExprData::UnaryExpression(un) => expr = un.argument(self.ast),
                ExprData::BinaryExpression(bin) => {
                    if self.expr_may_write_local_reg(bin.left(self.ast)) {
                        return true;
                    }
                    expr = bin.right(self.ast);
                }
                ExprData::LogicalExpression(log) => {
                    if self.expr_may_write_local_reg(log.left(self.ast)) {
                        return true;
                    }
                    expr = log.right(self.ast);
                }
                ExprData::ConditionalExpression(cond) => {
                    if self.expr_may_write_local_reg(cond.test(self.ast))
                        || self.expr_may_write_local_reg(cond.consequent(self.ast))
                    {
                        return true;
                    }
                    expr = cond.alternate(self.ast);
                }
                ExprData::MemberExpression(mem) => {
                    if self.member_key_may_write_local_reg(mem) {
                        return true;
                    }
                    expr = mem.object(self.ast);
                }
                ExprData::CallExpression(call) => {
                    let callee = call.callee(self.ast);
                    // A direct `eval` can assign to any local in scope.
                    if let ExprData::IdentifierReference(ident) = self.ast.expr_data(callee)
                        && self.ast.get_utf8(ident.name(self.ast)) == "eval"
                    {
                        return true;
                    }
                    for id in call.arguments(self.ast).iter() {
                        let arg = self.ast.get_node_in_sub_range(id);
                        let arg = match self.ast.argument_data(arg) {
                            ArgumentData::Expr(e) => e,
                            ArgumentData::SpreadElement(sp) => sp.argument(self.ast),
                        };
                        if self.expr_may_write_local_reg(arg) {
                            return true;
                        }
                    }
                    expr = callee;
                }
                _ => return true,
            }
        }
    }

    /// Returns `false` only when evaluating `expr` cannot call a function that the script
    /// declares or creates, so it cannot replace a global function binding.
    ///
    /// The check is conservative: expression kinds that it does not inspect return `true`.
    /// A conversion of an operand or a getter can run script code, which this check ignores.
    fn expr_may_call(&self, mut expr: Expr<B>) -> bool {
        loop {
            match self.ast.expr_data(expr) {
                ExprData::NumericLiteral(_)
                | ExprData::StringLiteral(_)
                | ExprData::BooleanLiteral(_)
                | ExprData::NullLiteral(_)
                | ExprData::BigIntLiteral(_)
                | ExprData::RegExpLiteral(_)
                | ExprData::ThisExpression(_)
                | ExprData::IdentifierReference(_)
                | ExprData::Function(_)
                | ExprData::ArrowFunctionExpression(_) => return false,
                ExprData::ParenthesizedExpression(p) => expr = p.expression(self.ast),
                ExprData::UnaryExpression(un) => expr = un.argument(self.ast),
                ExprData::BinaryExpression(bin) => {
                    if self.expr_may_call(bin.left(self.ast)) {
                        return true;
                    }
                    expr = bin.right(self.ast);
                }
                ExprData::LogicalExpression(log) => {
                    if self.expr_may_call(log.left(self.ast)) {
                        return true;
                    }
                    expr = log.right(self.ast);
                }
                ExprData::ConditionalExpression(cond) => {
                    if self.expr_may_call(cond.test(self.ast))
                        || self.expr_may_call(cond.consequent(self.ast))
                    {
                        return true;
                    }
                    expr = cond.alternate(self.ast);
                }
                ExprData::MemberExpression(mem) => {
                    if mem.computed(self.ast) {
                        match self.ast.property_key_data(mem.property(self.ast)) {
                            PropertyKeyData::Expr(e) => {
                                if self.expr_may_call(e) {
                                    return true;
                                }
                            }
                            PropertyKeyData::IdentifierName(_) => return true,
                        }
                    }
                    expr = mem.object(self.ast);
                }
                _ => return true,
            }
        }
    }

    /// Returns `false` only when evaluating `args` cannot call a function that the script
    /// declares or creates.
    fn args_may_call(&self, args: SubRange<Argument<B>>) -> bool {
        args.iter().any(
            |id| match self.ast.argument_data(self.ast.get_node_in_sub_range(id)) {
                ArgumentData::Expr(e) => self.expr_may_call(e),
                ArgumentData::SpreadElement(_) => true,
            },
        )
    }

    /// Compiles `expr` whose value nobody reads into the scratch register `dst`.
    fn compile_expr_for_effect(&mut self, expr: Expr<B>, dst: u16) -> CompileResult {
        match self.ast.expr_data(expr) {
            ExprData::ParenthesizedExpression(p) => {
                self.compile_expr_for_effect(p.expression(self.ast), dst)
            }
            ExprData::UpdateExpression(upd) => self.compile_update(upd, dst, false),
            ExprData::AssignmentExpression(assign) => self.compile_assignment(assign, dst, false),
            _ => self.compile_expr_into(expr, dst),
        }
    }

    /// Emits the old value of a postfix `++` or `--` into `dst`: `ToNumeric(old)`,
    /// which is also the value that the update adds 1 to or subtracts 1 from. When
    /// nobody reads the result, `val` is not converted, as the update converts it.
    fn emit_postfix_old_value(&mut self, dst: u16, val: u16, result_used: bool) {
        if result_used {
            self.cur_mut().emit(Instr::ToNumeric { dst: val, src: val });
            if dst != val {
                self.cur_mut().emit(Instr::Move { dst, src: val });
            }
        }
    }

    fn compile_update(
        &mut self,
        upd: UpdateExpression<B>,
        dst: u16,
        result_used: bool,
    ) -> CompileResult {
        let is_inc = upd.operator(self.ast) == UpdateOperator::Increment;
        let prefix = upd.prefix(self.ast);
        let arg = upd.argument(self.ast);

        match self.ast.simple_assignment_target_data(arg) {
            SimpleAssignmentTargetData::IdentifierReference(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast));
                self.emit_ref_tdz_check(ident.node_id().into_raw(), name);
                if !self.with_applies(name) {
                    if let Some((storage, is_const)) = self.cur().lookup_local_with_const(name) {
                        if is_const {
                            let msg = self.intern_str("Assignment to constant variable.");
                            self.cur_mut().emit(Instr::ThrowTypeError { msg });
                            return Ok(());
                        }
                        if let VarStorage::LocalReg(r) = storage {
                            if prefix {
                                self.cur_mut().emit(if is_inc {
                                    Instr::Inc { reg: r }
                                } else {
                                    Instr::Dec { reg: r }
                                });
                                if result_used && dst != r {
                                    self.cur_mut().emit(Instr::Move { dst, src: r });
                                }
                            } else {
                                self.emit_postfix_old_value(dst, r, result_used);
                                self.cur_mut().emit(if is_inc {
                                    Instr::Inc { reg: r }
                                } else {
                                    Instr::Dec { reg: r }
                                });
                            }
                            return Ok(());
                        }
                    } else if self.is_const_binding(name) {
                        let msg = self.intern_str("Assignment to constant variable.");
                        self.cur_mut().emit(Instr::ThrowTypeError { msg });
                        return Ok(());
                    }
                }

                let save = self.cur().next_reg;
                // Resolve the reference once for both the read and the write.
                let base = self.emit_resolve_with(name);
                let cur_val = self.cur_mut().alloc_reg();
                match base {
                    Some(base) => self.emit_load_resolved_var(base, cur_val, name),
                    None => self.emit_load_var(cur_val, name),
                }
                if !prefix {
                    self.emit_postfix_old_value(dst, cur_val, result_used);
                }
                self.cur_mut().emit(if is_inc {
                    Instr::Inc { reg: cur_val }
                } else {
                    Instr::Dec { reg: cur_val }
                });
                match base {
                    Some(base) => self.emit_store_resolved_var(base, name, cur_val)?,
                    None => self.emit_store_var(name, cur_val)?,
                }
                if prefix && result_used && dst != cur_val {
                    self.cur_mut().emit(Instr::Move { dst, src: cur_val });
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            SimpleAssignmentTargetData::MemberExpression(mem) if self.is_super_member(mem) => {
                let save = self.cur().next_reg;
                let (base_reg, key_reg) = self.compile_super_reference(mem, true)?;
                let val_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::GetSuperRef {
                    dst: val_reg,
                    base: base_reg,
                    key: key_reg,
                });
                if !prefix {
                    self.emit_postfix_old_value(dst, val_reg, result_used);
                }
                self.cur_mut().emit(if is_inc {
                    Instr::Inc { reg: val_reg }
                } else {
                    Instr::Dec { reg: val_reg }
                });
                self.emit_set_super_ref(base_reg, key_reg, val_reg);
                if prefix && result_used && dst != val_reg {
                    self.cur_mut().emit(Instr::Move { dst, src: val_reg });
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
                    && let Some(pname) = self.private_key_name(mem.property(self.ast))
                {
                    self.emit_get_private(val_reg, obj_reg, pname)?;
                    if !prefix {
                        self.emit_postfix_old_value(dst, val_reg, result_used);
                    }
                    self.cur_mut().emit(if is_inc {
                        Instr::Inc { reg: val_reg }
                    } else {
                        Instr::Dec { reg: val_reg }
                    });
                    self.emit_set_private(obj_reg, pname, val_reg)?;
                    if prefix && result_used && dst != val_reg {
                        self.cur_mut().emit(Instr::Move { dst, src: val_reg });
                    }
                } else if !mem.computed(self.ast)
                    && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
                {
                    let key_id = self.intern_cow(key_name);
                    let ic1 = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::GetProp {
                        dst: val_reg,
                        obj: obj_reg,
                        key: key_id,
                        ic: ic1,
                    });
                    if !prefix {
                        self.emit_postfix_old_value(dst, val_reg, result_used);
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
                    if prefix && result_used && dst != val_reg {
                        self.cur_mut().emit(Instr::Move { dst, src: val_reg });
                    }
                } else {
                    let key_reg = self.cur_mut().alloc_reg();
                    self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                    // The read and the write convert an object key once.
                    self.cur_mut().emit(Instr::ToElemKey {
                        obj: obj_reg,
                        key: key_reg,
                    });
                    self.cur_mut().emit(Instr::GetElem {
                        dst: val_reg,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    if !prefix {
                        self.emit_postfix_old_value(dst, val_reg, result_used);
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
                    if prefix && result_used && dst != val_reg {
                        self.cur_mut().emit(Instr::Move { dst, src: val_reg });
                    }
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            _ => Err(CompileFailure::error("Unsupported update target")),
        }
    }

    /// Returns the register of `ident` when assigning to it writes directly to a
    /// mutable register-backed local with no `with` lookup, no TDZ check, and no
    /// module live-export synchronization.
    fn direct_mutable_local_reg(&self, ident: IdentifierReference<B>) -> Option<u16> {
        let node = ident.node_id().into_raw();
        let name = self.ast.get_utf8(ident.name(self.ast));
        if self.with_applies(name)
            || self.needs_tdz_check(node)
            || self
                .cold
                .as_deref()
                .is_some_and(|c| !c.param_tdz_refs.is_empty() && c.param_tdz_refs.contains(&node))
        {
            return None;
        }
        let fn_idx = self.fn_stack.len() - 1;
        let (storage, scope_depth, kind) = self.fn_stack[fn_idx].lookup_local_full(name)?;
        if kind != BindingKind::Mutable {
            return None;
        }
        if self.is_module && fn_idx == 0 && scope_depth == 1 {
            return None;
        }
        match storage {
            VarStorage::LocalReg(r) => Some(r),
            VarStorage::LocalCell(_) | VarStorage::Upvalue(_) => None,
        }
    }

    /// Returns the local register of `expr` when reading it has no side effects,
    /// no `with` lookup, and no TDZ check.
    fn pure_local_reg_expr(&self, mut expr: Expr<B>) -> Option<u16> {
        loop {
            match self.ast.expr_data(expr) {
                ExprData::ParenthesizedExpression(p) => expr = p.expression(self.ast),
                ExprData::IdentifierReference(ident) => {
                    let node = ident.node_id().into_raw();
                    let name = self.ast.get_utf8(ident.name(self.ast));
                    if self.with_applies(name)
                        || self.needs_tdz_check(node)
                        || self.cold.as_deref().is_some_and(|c| {
                            !c.param_tdz_refs.is_empty() && c.param_tdz_refs.contains(&node)
                        })
                    {
                        return None;
                    }
                    return match self.cur().lookup_local(name)? {
                        VarStorage::LocalReg(r) => Some(r),
                        VarStorage::LocalCell(_) | VarStorage::Upvalue(_) => None,
                    };
                }
                _ => return None,
            }
        }
    }

    /// Returns `true` when compiling `expr` into `dst` (including via
    /// [`Self::compile_named_expr_into`] with a static name) writes `dst` only once
    /// upon normal completion, never before any sub-expression or fallible operation.
    fn expr_writes_dst_only_at_completion(&self, mut expr: Expr<B>) -> bool {
        loop {
            match self.ast.expr_data(expr) {
                ExprData::ParenthesizedExpression(p) => expr = p.expression(self.ast),
                ExprData::NumericLiteral(_)
                | ExprData::BigIntLiteral(_)
                | ExprData::StringLiteral(_)
                | ExprData::BooleanLiteral(_)
                | ExprData::NullLiteral(_)
                | ExprData::RegExpLiteral(_)
                | ExprData::BinaryExpression(_)
                | ExprData::NewExpression(_)
                | ExprData::Function(_)
                | ExprData::ArrowFunctionExpression(_) => return true,
                ExprData::ThisExpression(_) => {
                    return match self.enclosing_derived_ctor() {
                        None => true,
                        Some(ctor) if !self.cur().is_arrow => ctor.this_initialized,
                        Some(ctor) => ctor.derived_ctor_fn_var().is_none(),
                    };
                }
                ExprData::IdentifierReference(ident) => {
                    let name = self.ast.get_utf8(ident.name(self.ast));
                    return !self.needs_tdz_check(ident.node_id().into_raw())
                        && !self.with_applies(name)
                        && !self.has_imported_binding(name);
                }
                ExprData::UnaryExpression(un) => {
                    return matches!(
                        un.operator(self.ast),
                        UnaryOperator::Void
                            | UnaryOperator::Negate
                            | UnaryOperator::Positive
                            | UnaryOperator::LogicalNot
                            | UnaryOperator::BitwiseNot
                    );
                }
                ExprData::CallExpression(call) => return !call.optional(self.ast),
                ExprData::MemberExpression(mem) => return !mem.optional(self.ast),
                _ => return false,
            }
        }
    }

    fn compile_assignment(
        &mut self,
        assign: AssignmentExpression<B>,
        dst: u16,
        result_used: bool,
    ) -> CompileResult {
        let op = assign.operator(self.ast);
        let left = assign.left(self.ast);
        let right = assign.right(self.ast);

        // NamedEvaluation applies only when the target is a bare identifier reference;
        // a parenthesized target such as `(x) = function () {}` leaves the function anonymous.
        let fn_name = match self.ast.assignment_target_data(left) {
            AssignmentTargetData::SimpleAssignmentTarget(simple)
                if self.ast.span(left.node_id()).start == self.ast.span(assign.node_id()).start =>
            {
                match self.ast.simple_assignment_target_data(simple) {
                    SimpleAssignmentTargetData::IdentifierReference(ident) => Some(FnName::Static(
                        Cow::Borrowed(self.ast.get_utf8(ident.name(self.ast))),
                    )),
                    _ => None,
                }
            }
            _ => None,
        };

        if let AssignmentTargetData::SimpleAssignmentTarget(simple) =
            self.ast.assignment_target_data(left)
            && let SimpleAssignmentTargetData::MemberExpression(mem) =
                self.ast.simple_assignment_target_data(simple)
            && self.is_super_member(mem)
        {
            return self.compile_super_assignment(op, mem, right, dst);
        }

        if op == AssignmentOperator::Assign {
            // Inside a `with` statement, resolve the reference before evaluating the value.
            if let AssignmentTargetData::SimpleAssignmentTarget(simple) =
                self.ast.assignment_target_data(left)
            {
                match self.ast.simple_assignment_target_data(simple) {
                    SimpleAssignmentTargetData::IdentifierReference(ident) => {
                        let name = self.ast.get_utf8(ident.name(self.ast));
                        let save = self.cur().next_reg;
                        if self.with_applies(name) {
                            self.emit_param_tdz_throw(ident.node_id().into_raw(), name);
                        }
                        if let Some(base) = self.emit_resolve_with(name) {
                            self.compile_named_expr_into(right, dst, fn_name)?;
                            let node = ident.node_id().into_raw();
                            let name_id = self.intern_str(name);
                            self.emit_with_branch(
                                base,
                                |c| {
                                    c.cur_mut().emit(Instr::SetWithBinding {
                                        obj: base,
                                        name: name_id,
                                        src: dst,
                                    });
                                    Ok(())
                                },
                                |c| {
                                    if c.needs_tdz_check(node) {
                                        let tmp = c.cur_mut().alloc_reg();
                                        c.emit_load_declarative_var(tmp, name);
                                        c.emit_check_tdz(tmp, name);
                                    }
                                    c.emit_store_var_lexical(name, dst)
                                },
                            )?;
                            self.cur_mut().next_reg = save;
                            return Ok(());
                        }
                        if let Some(local_reg) = self.direct_mutable_local_reg(ident)
                            && self.expr_writes_dst_only_at_completion(right)
                        {
                            self.compile_named_expr_into(right, local_reg, fn_name)?;
                            if result_used && dst != local_reg {
                                self.cur_mut().emit(Instr::Move {
                                    dst,
                                    src: local_reg,
                                });
                            }
                            return Ok(());
                        }
                    }
                    SimpleAssignmentTargetData::MemberExpression(mem)
                        if !result_used
                            && let Some(val_reg) = self.pure_local_reg_expr(right)
                            && !self.expr_may_write_local_reg(mem.object(self.ast))
                            && !self.member_key_may_write_local_reg(mem) =>
                    {
                        let save = self.cur().next_reg;
                        let obj_reg = self.compile_operand(mem.object(self.ast))?;
                        let key = self.compile_member_target_key_operand(mem)?;
                        self.emit_member_store(obj_reg, key, val_reg)?;
                        self.cur_mut().next_reg = save;
                        return Ok(());
                    }
                    _ => {}
                }
            }
            if let AssignmentTargetData::SimpleAssignmentTarget(simple) =
                self.ast.assignment_target_data(left)
                && let SimpleAssignmentTargetData::MemberExpression(mem) =
                    self.ast.simple_assignment_target_data(simple)
            {
                self.compile_member_assignment(mem, right, dst)?;
                return Ok(());
            }
            self.compile_named_expr_into(right, dst, fn_name)?;
            self.store_assignment_target(left, dst)?;
            return Ok(());
        }

        // Compound assignment (`+=`, `-=`, etc.)
        let AssignmentTargetData::SimpleAssignmentTarget(simple) =
            self.ast.assignment_target_data(left)
        else {
            return Err(CompileFailure::error(
                "Invalid left-hand side in compound assignment",
            ));
        };

        match self.ast.simple_assignment_target_data(simple) {
            SimpleAssignmentTargetData::IdentifierReference(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast));
                self.emit_ref_tdz_check(ident.node_id().into_raw(), name);
                let save = self.cur().next_reg;
                // Resolve the reference once for both the read and the write.
                let base = self.emit_resolve_with(name);
                // Use the live register of a local only when the right operand cannot write
                // it. Otherwise `a += (a = 2)` would add to the new value of `a`.
                let lhs = if base.is_none()
                    && let Some(VarStorage::LocalReg(r)) = self.cur().lookup_local(name)
                    && !self.expr_may_write_local_reg(right)
                {
                    r
                } else {
                    let r = self.cur_mut().alloc_reg();
                    match base {
                        Some(base) => self.emit_load_resolved_var(base, r, name),
                        None => self.emit_load_var(r, name),
                    }
                    r
                };
                let direct_reg = self.direct_mutable_local_reg(ident);
                let is_logical = matches!(
                    op,
                    AssignmentOperator::LogicalAndAssign
                        | AssignmentOperator::LogicalOrAssign
                        | AssignmentOperator::NullishAssign
                );
                if is_logical {
                    if let Some(local_reg) = direct_reg
                        && (!result_used || dst == local_reg)
                        && self.expr_writes_dst_only_at_completion(right)
                    {
                        let skip = self
                            .emit_logical_assign_guard(op, local_reg, lhs)
                            .expect("logical assign guard");
                        self.compile_named_expr_into(right, local_reg, fn_name)?;
                        let after = self.cur().current_pc();
                        self.cur_mut().patch_jump(skip, after);
                    } else {
                        let skip = self
                            .emit_logical_assign_guard(op, dst, lhs)
                            .expect("logical assign guard");
                        self.compile_named_expr_into(right, dst, fn_name)?;
                        match base {
                            Some(base) => self.emit_store_resolved_var(base, name, dst)?,
                            None => self.emit_store_var(name, dst)?,
                        }
                        let after = self.cur().current_pc();
                        self.cur_mut().patch_jump(skip, after);
                    }
                } else if let Some(local_reg) = direct_reg {
                    self.emit_compound_op(op, local_reg, lhs, right)?;
                    if result_used && dst != local_reg {
                        self.cur_mut().emit(Instr::Move {
                            dst,
                            src: local_reg,
                        });
                    }
                } else {
                    self.emit_compound_op(op, dst, lhs, right)?;
                    match base {
                        Some(base) => self.emit_store_resolved_var(base, name, dst)?,
                        None => self.emit_store_var(name, dst)?,
                    }
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            SimpleAssignmentTargetData::MemberExpression(mem) => {
                let save = self.cur().next_reg;
                let obj_reg = self.cur_mut().alloc_reg();
                let cur_reg = self.cur_mut().alloc_reg();
                self.compile_expr_into(mem.object(self.ast), obj_reg)?;
                if !mem.computed(self.ast)
                    && let Some(pname) = self.private_key_name(mem.property(self.ast))
                {
                    self.emit_get_private(cur_reg, obj_reg, pname)?;
                    if let Some(skip) = self.emit_logical_assign_guard(op, dst, cur_reg) {
                        self.compile_expr_into(right, dst)?;
                        self.emit_set_private(obj_reg, pname, dst)?;
                        let after = self.cur().current_pc();
                        self.cur_mut().patch_jump(skip, after);
                    } else {
                        self.emit_compound_op(op, dst, cur_reg, right)?;
                        self.emit_set_private(obj_reg, pname, dst)?;
                    }
                } else if !mem.computed(self.ast)
                    && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
                {
                    let key_id = self.intern_cow(key_name);
                    let ic1 = self.cur_mut().alloc_ic();
                    self.cur_mut().emit(Instr::GetProp {
                        dst: cur_reg,
                        obj: obj_reg,
                        key: key_id,
                        ic: ic1,
                    });
                    if let Some(skip) = self.emit_logical_assign_guard(op, dst, cur_reg) {
                        self.compile_expr_into(right, dst)?;
                        let ic2 = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(Instr::SetProp {
                            obj: obj_reg,
                            key: key_id,
                            val: dst,
                            ic: ic2,
                        });
                        let after = self.cur().current_pc();
                        self.cur_mut().patch_jump(skip, after);
                    } else {
                        self.emit_compound_op(op, dst, cur_reg, right)?;
                        let ic2 = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(Instr::SetProp {
                            obj: obj_reg,
                            key: key_id,
                            val: dst,
                            ic: ic2,
                        });
                    }
                } else {
                    let key_reg = self.cur_mut().alloc_reg();
                    self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                    // The read and the write convert an object key once.
                    self.cur_mut().emit(Instr::ToElemKey {
                        obj: obj_reg,
                        key: key_reg,
                    });
                    self.cur_mut().emit(Instr::GetElem {
                        dst: cur_reg,
                        obj: obj_reg,
                        key: key_reg,
                    });
                    if let Some(skip) = self.emit_logical_assign_guard(op, dst, cur_reg) {
                        self.compile_expr_into(right, dst)?;
                        self.cur_mut().emit(Instr::SetElem {
                            obj: obj_reg,
                            key: key_reg,
                            val: dst,
                        });
                        let after = self.cur().current_pc();
                        self.cur_mut().patch_jump(skip, after);
                    } else {
                        self.emit_compound_op(op, dst, cur_reg, right)?;
                        self.cur_mut().emit(Instr::SetElem {
                            obj: obj_reg,
                            key: key_reg,
                            val: dst,
                        });
                    }
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            _ => Err(CompileFailure::error(
                "Unsupported compound assignment target",
            )),
        }
    }

    fn emit_logical_assign_guard(
        &mut self,
        op: AssignmentOperator,
        dst: u16,
        lhs: u16,
    ) -> Option<usize> {
        let is_logical = matches!(
            op,
            AssignmentOperator::LogicalAndAssign
                | AssignmentOperator::LogicalOrAssign
                | AssignmentOperator::NullishAssign
        );
        if !is_logical {
            return None;
        }
        if dst != lhs {
            self.cur_mut().emit(Instr::Move { dst, src: lhs });
        }
        Some(match op {
            AssignmentOperator::LogicalAndAssign => self.cur_mut().emit(Instr::JumpIfFalse {
                cond: dst,
                target: 0,
            }),
            AssignmentOperator::LogicalOrAssign => self.cur_mut().emit(Instr::JumpIfTrue {
                cond: dst,
                target: 0,
            }),
            AssignmentOperator::NullishAssign => self.cur_mut().emit(Instr::JumpIfNotNullish {
                val: dst,
                target: 0,
            }),
            _ => unreachable!(),
        })
    }

    fn emit_compound_op(
        &mut self,
        op: AssignmentOperator,
        dst: u16,
        lhs: u16,
        right: Expr<B>,
    ) -> CompileResult {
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

        if matches!(
            op,
            AssignmentOperator::AddAssign | AssignmentOperator::SubtractAssign
        ) && let Some(imm) = self.expr_i16_literal(right)
        {
            let instr = if op == AssignmentOperator::AddAssign {
                Instr::AddIntImm { dst, lhs, imm }
            } else {
                Instr::SubIntImm { dst, lhs, imm }
            };
            self.cur_mut().emit(instr);
            return Ok(());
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

    /// Compiles `obj[key] = right` for a non-`super` member target into `dst`. ECMA-262
    /// evaluates the object and the key before `right`, so a write in `right` to a local that
    /// holds the object or the key must not change the target.
    fn compile_member_assignment(
        &mut self,
        mem: MemberExpression<B>,
        right: Expr<B>,
        dst: u16,
    ) -> CompileResult {
        let save = self.cur().next_reg;
        let right_writes = self.expr_may_write_local_reg(right);
        // `right` is compiled into `dst`, which can be the register of a local operand.
        let obj_start = self.cur().next_reg;
        let obj_reg = self.compile_operand(mem.object(self.ast))?;
        let obj_reg = if obj_reg < obj_start
            && (obj_reg == dst || right_writes || self.member_key_may_write_local_reg(mem))
        {
            let copy = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::Move {
                dst: copy,
                src: obj_reg,
            });
            copy
        } else {
            obj_reg
        };
        let key_start = self.cur().next_reg;
        let key = match self.compile_member_target_key_operand(mem)? {
            MemberTargetKey::Computed(key_reg)
                if key_reg < key_start && (key_reg == dst || right_writes) =>
            {
                let copy = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::Move {
                    dst: copy,
                    src: key_reg,
                });
                MemberTargetKey::Computed(copy)
            }
            key => key,
        };
        self.compile_expr_into(right, dst)?;
        self.emit_member_store(obj_reg, key, dst)?;
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn store_assignment_target(
        &mut self,
        target: AssignmentTarget<B>,
        val_reg: u16,
    ) -> CompileResult {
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
    ) -> CompileResult {
        match self.ast.simple_assignment_target_data(target) {
            SimpleAssignmentTargetData::IdentifierReference(ident) => {
                let name = self.ast.get_utf8(ident.name(self.ast));
                self.emit_ref_tdz_check(ident.node_id().into_raw(), name);
                self.emit_store_var(name, val_reg)?;
                Ok(())
            }
            SimpleAssignmentTargetData::MemberExpression(mem) if self.is_super_member(mem) => {
                let save = self.cur().next_reg;
                let (base_reg, key_reg) = self.compile_super_reference(mem, false)?;
                self.emit_set_super_ref(base_reg, key_reg, val_reg);
                self.cur_mut().next_reg = save;
                Ok(())
            }
            SimpleAssignmentTargetData::MemberExpression(mem) => {
                let save = self.cur().next_reg;
                // A write to the local in the key, as in `a[(a = b, "k")] = v`, must not change
                // the object to store to.
                let obj_reg = self.compile_operand_kept(mem.object(self.ast), |c| {
                    c.member_key_may_write_local_reg(mem)
                })?;
                let key = self.compile_member_target_key_operand(mem)?;
                self.emit_member_store(obj_reg, key, val_reg)?;
                self.cur_mut().next_reg = save;
                Ok(())
            }
            _ => Err(CompileFailure::error("Unsupported assignment target")),
        }
    }

    /// Returns `true` if `mem` is a super property (`super.x` or `super[x]`).
    fn is_super_member(&self, mem: MemberExpression<B>) -> bool {
        matches!(self.ast.expr_data(mem.object(self.ast)), ExprData::Super(_))
    }

    /// Evaluates the super property reference `mem` (ECMA-262 `MakeSuperPropertyReference`)
    /// into two newly allocated registers and returns them as `(base, key)`.
    ///
    /// The key stays unconverted, so that `GetSuperRef` and `SetSuperRef` perform
    /// `ToPropertyKey` after `GetSuperBase`. When `to_key` is `true`, an object key is
    /// converted to a primitive at once instead, for a reference that is read and then
    /// written, so that user code in the conversion runs only once. The conversion is
    /// skipped for a `null` or `undefined` base, so that `GetSuperRef` throws first, as in
    /// ECMA-262 `GetValue`.
    fn compile_super_reference(
        &mut self,
        mem: MemberExpression<B>,
        to_key: bool,
    ) -> CompileResult<(u16, u16)> {
        self.emit_super_this_check();
        let key_reg = self.cur_mut().alloc_reg();
        let base_reg = self.cur_mut().alloc_reg();
        if !mem.computed(self.ast)
            && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
        {
            let sid = self.intern_cow(key_name);
            let cid = self.add_const(ConstValue::Str(sid));
            self.cur_mut().emit(Instr::LoadConst {
                dst: key_reg,
                idx: cid,
            });
            self.cur_mut().emit(Instr::GetSuperBase { dst: base_reg });
        } else {
            self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
            self.cur_mut().emit(Instr::GetSuperBase { dst: base_reg });
            if to_key {
                self.cur_mut().emit(Instr::ToElemKey {
                    obj: base_reg,
                    key: key_reg,
                });
            }
        }
        Ok((base_reg, key_reg))
    }

    fn emit_set_super_ref(&mut self, base: u16, key: u16, val: u16) {
        let strict = u16::from(self.cur().strict);
        self.cur_mut().emit(Instr::SetSuperRef {
            base,
            key,
            val,
            strict,
        });
    }

    /// Compiles the assignment `super.x op right` or `super[x] op right` into `dst`.
    fn compile_super_assignment(
        &mut self,
        op: AssignmentOperator,
        mem: MemberExpression<B>,
        right: Expr<B>,
        dst: u16,
    ) -> CompileResult {
        let save = self.cur().next_reg;
        if op == AssignmentOperator::Assign {
            let (base_reg, key_reg) = self.compile_super_reference(mem, false)?;
            self.compile_expr_into(right, dst)?;
            self.emit_set_super_ref(base_reg, key_reg, dst);
            self.cur_mut().next_reg = save;
            return Ok(());
        }
        let (base_reg, key_reg) = self.compile_super_reference(mem, true)?;
        let cur_reg = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::GetSuperRef {
            dst: cur_reg,
            base: base_reg,
            key: key_reg,
        });
        if let Some(skip) = self.emit_logical_assign_guard(op, dst, cur_reg) {
            self.compile_expr_into(right, dst)?;
            self.emit_set_super_ref(base_reg, key_reg, dst);
            let after = self.cur().current_pc();
            self.cur_mut().patch_jump(skip, after);
        } else {
            self.emit_compound_op(op, dst, cur_reg, right)?;
            self.emit_set_super_ref(base_reg, key_reg, dst);
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Evaluates the property part of the member assignment target `mem`. A computed key is
    /// evaluated into a newly allocated register.
    fn compile_member_target_key(
        &mut self,
        mem: MemberExpression<B>,
    ) -> CompileResult<MemberTargetKey<'a>> {
        if !mem.computed(self.ast)
            && let Some(pname) = self.private_key_name(mem.property(self.ast))
        {
            Ok(MemberTargetKey::Private(pname))
        } else if !mem.computed(self.ast)
            && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
        {
            Ok(MemberTargetKey::Static(self.intern_cow(key_name)))
        } else {
            let key_reg = self.cur_mut().alloc_reg();
            self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
            Ok(MemberTargetKey::Computed(key_reg))
        }
    }

    /// Evaluates the property part of `mem` when the store executes immediately after,
    /// returning an existing local register directly for a computed identifier key.
    fn compile_member_target_key_operand(
        &mut self,
        mem: MemberExpression<B>,
    ) -> CompileResult<MemberTargetKey<'a>> {
        if !mem.computed(self.ast)
            && let Some(pname) = self.private_key_name(mem.property(self.ast))
        {
            Ok(MemberTargetKey::Private(pname))
        } else if !mem.computed(self.ast)
            && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
        {
            Ok(MemberTargetKey::Static(self.intern_cow(key_name)))
        } else {
            let key_reg = self.compile_property_key_operand(mem.property(self.ast))?;
            Ok(MemberTargetKey::Computed(key_reg))
        }
    }

    /// Stores `val_reg` to the property `key` of the object in `obj_reg`.
    fn emit_member_store(
        &mut self,
        obj_reg: u16,
        key: MemberTargetKey<'a>,
        val_reg: u16,
    ) -> CompileResult {
        match key {
            MemberTargetKey::Private(pname) => self.emit_set_private(obj_reg, pname, val_reg)?,
            MemberTargetKey::Static(key_id) => {
                let ic = self.cur_mut().alloc_ic();
                self.cur_mut().emit(Instr::SetProp {
                    obj: obj_reg,
                    key: key_id,
                    val: val_reg,
                    ic,
                });
            }
            MemberTargetKey::Computed(key_reg) => {
                self.cur_mut().emit(Instr::SetElem {
                    obj: obj_reg,
                    key: key_reg,
                    val: val_reg,
                });
            }
        }
        Ok(())
    }

    /// Returns the member expression of a destructuring assignment target whose reference
    /// ECMA-262 evaluates before the value to assign. This includes a `super` member.
    fn member_assignment_target(&self, pat: BindingPattern<B>) -> Option<MemberExpression<B>> {
        let BindingPatternData::SimpleAssignmentTarget(target) = self.ast.binding_pattern_data(pat)
        else {
            return None;
        };
        let SimpleAssignmentTargetData::MemberExpression(mem) =
            self.ast.simple_assignment_target_data(target)
        else {
            return None;
        };
        Some(mem)
    }

    /// Splits the destructuring assignment element `pat` into a member target and its
    /// initializer. Returns `None` when the target is not a member expression.
    fn member_destructuring_element(
        &self,
        pat: BindingPattern<B>,
    ) -> Option<(MemberExpression<B>, Option<Expr<B>>)> {
        if let BindingPatternData::AssignmentPattern(assign) = self.ast.binding_pattern_data(pat) {
            let mem = self.member_assignment_target(assign.left(self.ast))?;
            return Some((mem, Some(assign.right(self.ast))));
        }
        Some((self.member_assignment_target(pat)?, None))
    }

    /// Evaluates the reference of the member assignment target `mem` into newly allocated
    /// registers, so that code that runs before the store cannot change it.
    fn compile_member_target_reference(
        &mut self,
        mem: MemberExpression<B>,
    ) -> CompileResult<MemberTargetRef<'a>> {
        if self.is_super_member(mem) {
            let (base, key) = self.compile_super_reference(mem, false)?;
            return Ok(MemberTargetRef::Super { base, key });
        }
        let obj = self.cur_mut().alloc_reg();
        self.compile_expr_into(mem.object(self.ast), obj)?;
        let key = self.compile_member_target_key(mem)?;
        Ok(MemberTargetRef::Member { obj, key })
    }

    /// Stores `val_reg` through a member reference that
    /// [`Self::compile_member_target_reference`] evaluated.
    fn emit_member_target_store(
        &mut self,
        target: MemberTargetRef<'a>,
        val_reg: u16,
    ) -> CompileResult {
        match target {
            MemberTargetRef::Member { obj, key } => self.emit_member_store(obj, key, val_reg),
            MemberTargetRef::Super { base, key } => {
                self.emit_set_super_ref(base, key, val_reg);
                Ok(())
            }
        }
    }

    /// Stores `val_reg` through an evaluated member reference, after it replaces an
    /// `undefined` value with the value of the initializer `init`. Overwrites `val_reg`.
    fn emit_member_element_store(
        &mut self,
        target: MemberTargetRef<'a>,
        init: Option<Expr<B>>,
        val_reg: u16,
    ) -> CompileResult {
        if let Some(init) = init {
            let save = self.cur().next_reg;
            let undef_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::LoadUndef { dst: undef_reg });
            let eq_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::StrictEq {
                dst: eq_reg,
                lhs: val_reg,
                rhs: undef_reg,
            });
            let skip = self.cur_mut().emit(Instr::JumpIfFalse {
                cond: eq_reg,
                target: 0,
            });
            self.cur_mut().next_reg = save;
            self.compile_expr_into(init, val_reg)?;
            let after = self.cur().current_pc();
            self.cur_mut().patch_jump(skip, after);
        }
        self.emit_member_target_store(target, val_reg)
    }

    fn compile_member_get(&mut self, mem: MemberExpression<B>, dst: u16) -> CompileResult {
        let save = self.cur().next_reg;
        if matches!(self.ast.expr_data(mem.object(self.ast)), ExprData::Super(_)) {
            self.emit_super_this_check();
            if !mem.computed(self.ast)
                && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
            {
                let key_id = self.intern_cow(key_name);
                self.cur_mut()
                    .emit(Instr::GetSuperProp { dst, key: key_id });
            } else {
                let key_reg = self.cur_mut().alloc_reg();
                self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                self.cur_mut()
                    .emit(Instr::GetSuperElem { dst, key: key_reg });
            }
            self.cur_mut().next_reg = save;
            return Ok(());
        }

        // A write to the local in the key, as in `a[(a = b, 0)]`, must not change the object
        // to read from.
        let obj_reg = self.compile_operand_kept(mem.object(self.ast), |c| {
            c.member_key_may_write_local_reg(mem)
        })?;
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
            && let Some(pname) = self.private_key_name(mem.property(self.ast))
        {
            self.emit_get_private(dst, obj_reg, pname)?;
        } else if !mem.computed(self.ast)
            && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
        {
            let key_id = self.intern_cow(key_name);
            let ic = self.cur_mut().alloc_ic();
            self.cur_mut().emit(Instr::GetProp {
                dst,
                obj: obj_reg,
                key: key_id,
                ic,
            });
        } else {
            let key_reg = self.compile_property_key_operand(mem.property(self.ast))?;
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

    fn compile_chain_root(&mut self, expr: Expr<B>, dst: u16) -> CompileResult {
        let mut short_jumps = Vec::new();
        self.compile_chain_step(expr, dst, &mut short_jumps)?;
        self.finish_chain(short_jumps, Instr::LoadUndef { dst });
        Ok(())
    }

    fn finish_chain(&mut self, short_jumps: Vec<usize>, short_result: Instr) {
        if !short_jumps.is_empty() {
            let jump_end = self.cur_mut().emit(Instr::Jump { target: 0 });
            let short_pc = self.cur().current_pc();
            for jp in short_jumps {
                self.cur_mut().patch_jump(jp, short_pc);
            }
            self.cur_mut().emit(short_result);
            let end_pc = self.cur().current_pc();
            self.cur_mut().patch_jump(jump_end, end_pc);
        }
    }

    fn compile_chain_step(
        &mut self,
        expr: Expr<B>,
        dst: u16,
        short_jumps: &mut Vec<usize>,
    ) -> CompileResult {
        match self.ast.expr_data(expr) {
            ExprData::ParenthesizedExpression(p) => {
                self.compile_chain_step(p.expression(self.ast), dst, short_jumps)
            }
            // A super property cannot be optional, so it starts a chain like any other operand.
            ExprData::MemberExpression(mem) if self.is_super_member(mem) => {
                self.compile_member_get(mem, dst)
            }
            ExprData::MemberExpression(mem) => {
                let save = self.cur().next_reg;
                let obj_reg = self.cur_mut().alloc_reg();
                self.compile_chain_step(mem.object(self.ast), obj_reg, short_jumps)?;
                if mem.optional(self.ast) {
                    let jp = self.cur_mut().emit(Instr::JumpIfNullish {
                        val: obj_reg,
                        target: 0,
                    });
                    short_jumps.push(jp);
                }
                if !mem.computed(self.ast)
                    && let Some(pname) = self.private_key_name(mem.property(self.ast))
                {
                    self.emit_get_private(dst, obj_reg, pname)?;
                } else if !mem.computed(self.ast)
                    && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
                {
                    let key_id = self.intern_cow(key_name);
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
                self.cur_mut().next_reg = save;
                Ok(())
            }
            // `super(...)` cannot be optional either.
            ExprData::CallExpression(call)
                if matches!(
                    self.ast.expr_data(call.callee(self.ast)),
                    ExprData::Super(_)
                ) =>
            {
                self.compile_call(call, dst)
            }
            ExprData::CallExpression(call) => {
                let callee = call.callee(self.ast);
                if self.is_fast()
                    && let ExprData::IdentifierReference(ident) = self.ast.expr_data(callee)
                    && self.ast.get_utf8(ident.name(self.ast)) == "eval"
                {
                    return Err(CompileFailure::Bail);
                }
                let save = self.cur().next_reg;
                let this_reg = self.cur_mut().alloc_reg();
                let callee_reg = self.cur_mut().alloc_reg();
                if let ExprData::MemberExpression(mem) = self.ast.expr_data(callee)
                    && self.is_super_member(mem)
                {
                    self.compile_member_callee(mem, this_reg, callee_reg)?;
                } else if let ExprData::MemberExpression(mem) = self.ast.expr_data(callee) {
                    self.compile_chain_step(mem.object(self.ast), this_reg, short_jumps)?;
                    if mem.optional(self.ast) {
                        let jp = self.cur_mut().emit(Instr::JumpIfNullish {
                            val: this_reg,
                            target: 0,
                        });
                        short_jumps.push(jp);
                    }
                    if !mem.computed(self.ast)
                        && let Some(pname) = self.private_key_name(mem.property(self.ast))
                    {
                        self.emit_get_private(callee_reg, this_reg, pname)?;
                    } else if !mem.computed(self.ast)
                        && let Some(key_name) =
                            self.static_property_key_name(mem.property(self.ast))
                    {
                        let key_id = self.intern_cow(key_name);
                        let ic = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(Instr::GetProp {
                            dst: callee_reg,
                            obj: this_reg,
                            key: key_id,
                            ic,
                        });
                    } else {
                        let key_reg = self.cur_mut().alloc_reg();
                        self.compile_property_key_expr(mem.property(self.ast), key_reg)?;
                        self.cur_mut().emit(Instr::GetElem {
                            dst: callee_reg,
                            obj: this_reg,
                            key: key_reg,
                        });
                    }
                } else if !self.compile_with_callee(callee, callee_reg, this_reg) {
                    self.cur_mut().emit(Instr::LoadUndef { dst: this_reg });
                    self.compile_chain_step(callee, callee_reg, short_jumps)?;
                }

                if call.optional(self.ast) {
                    let jp = self.cur_mut().emit(Instr::JumpIfNullish {
                        val: callee_reg,
                        target: 0,
                    });
                    short_jumps.push(jp);
                }

                let args = call.arguments(self.ast);
                let has_spread = args.iter().any(|id| {
                    matches!(
                        self.ast.argument_data(self.ast.get_node_in_sub_range(id)),
                        ArgumentData::SpreadElement(_)
                    )
                });
                if has_spread {
                    let arr_reg = self.cur_mut().alloc_reg();
                    self.cur_mut().emit(Instr::NewArray {
                        dst: arr_reg,
                        start: 0,
                        count: 0,
                    });
                    let tmp = self.cur_mut().alloc_reg();
                    for id in args.iter() {
                        let arg = self.ast.get_node_in_sub_range(id);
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
                } else {
                    let argc = args.len() as u16;
                    let args_start = self.cur_mut().alloc_regs(argc);
                    for (i, id) in args.iter().enumerate() {
                        let arg = self.ast.get_node_in_sub_range(id);
                        if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                            self.compile_expr_into(e, args_start + i as u16)?;
                        }
                    }
                    self.cur_mut().emit(Instr::CallWithThis {
                        dst,
                        callee: callee_reg,
                        this_reg,
                        args_start,
                        argc,
                    });
                }
                self.cur_mut().next_reg = save;
                Ok(())
            }
            _ => self.compile_expr_into(expr, dst),
        }
    }

    fn compile_tagged_template(
        &mut self,
        tagged: TaggedTemplateExpression<B>,
        dst: u16,
    ) -> CompileResult {
        let save = self.cur().next_reg;
        let tag_expr = tagged.tag(self.ast);
        let this_reg = self.cur_mut().alloc_reg();
        let callee_reg = self.cur_mut().alloc_reg();

        if let ExprData::MemberExpression(mem) = self.ast.expr_data(tag_expr) {
            self.compile_member_callee(mem, this_reg, callee_reg)?;
        } else if !self.compile_with_callee(tag_expr, callee_reg, this_reg) {
            self.cur_mut().emit(Instr::LoadUndef { dst: this_reg });
            self.compile_expr_into(tag_expr, callee_reg)?;
        }

        let tpl = tagged.quasi(self.ast);
        let quasis = tpl.quasis(self.ast);
        let exprs = tpl.expressions(self.ast);

        let mut cooked_ids = Vec::with_capacity(quasis.len());
        let mut raw_ids = Vec::with_capacity(quasis.len());
        for id in quasis.iter() {
            let q = self.ast.get_node_in_sub_range(id);
            let cooked = self.ast.get_wtf8(q.cooked(self.ast)).to_string_lossy();
            cooked_ids.push(self.intern_cow(cooked));
            let raw = self.ast.get_utf8(q.raw(self.ast));
            raw_ids.push(self.intern_str(raw));
        }
        let template_sites = &mut self.cold_mut().template_sites;
        let site_id = template_sites.len() as u32;
        template_sites.push((cooked_ids, raw_ids));

        let argc = (1 + exprs.len()) as u16;
        let args_start = self.cur_mut().alloc_regs(argc);
        self.cur_mut().emit(Instr::GetTemplateObject {
            dst: args_start,
            site_id,
        });
        for (i, id) in exprs.iter().enumerate() {
            let e = self.ast.get_node_in_sub_range(id);
            self.compile_expr_into(e, args_start + 1 + i as u16)?;
        }
        self.cur_mut().emit(Instr::CallWithThis {
            dst,
            callee: callee_reg,
            this_reg,
            args_start,
            argc,
        });
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Evaluates the object of the method callee `mem` into `this_reg` and the method into
    /// `callee_reg`. A super property (`super.m`, `super[k]`) uses the current `this` value.
    fn compile_member_callee(
        &mut self,
        mem: MemberExpression<B>,
        this_reg: u16,
        callee_reg: u16,
    ) -> CompileResult {
        if matches!(self.ast.expr_data(mem.object(self.ast)), ExprData::Super(_)) {
            self.emit_load_this(this_reg);
            if !mem.computed(self.ast)
                && let Some(kname) = self.static_property_key_name(mem.property(self.ast))
            {
                let key_id = self.intern_cow(kname);
                self.cur_mut().emit(Instr::GetSuperProp {
                    dst: callee_reg,
                    key: key_id,
                });
            } else {
                let kreg = self.cur_mut().alloc_reg();
                self.compile_property_key_expr(mem.property(self.ast), kreg)?;
                self.cur_mut().emit(Instr::GetSuperElem {
                    dst: callee_reg,
                    key: kreg,
                });
            }
        } else {
            self.compile_expr_into(mem.object(self.ast), this_reg)?;
            if !mem.computed(self.ast)
                && let Some(pname) = self.private_key_name(mem.property(self.ast))
            {
                self.emit_get_private(callee_reg, this_reg, pname)?;
            } else if !mem.computed(self.ast)
                && let Some(kname) = self.static_property_key_name(mem.property(self.ast))
            {
                let key_id = self.intern_cow(kname);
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
        }
        Ok(())
    }

    /// Compiles non-spread call arguments and returns `(args_start, argc)`.
    ///
    /// For a single argument, compiles via [`Self::compile_operand`] so a local
    /// register is passed directly without a temporary `Move`.
    fn compile_call_args(&mut self, args: SubRange<Argument<B>>) -> CompileResult<(u16, u16)> {
        let argc = args.len() as u16;
        if argc == 1 {
            let arg = self.ast.get_node_in_sub_range(args.iter().next().unwrap());
            if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                let r = self.compile_operand(e)?;
                return Ok((r, 1));
            } else if self.is_fast() {
                return Err(CompileFailure::Bail);
            }
        }
        let args_start = self.cur_mut().alloc_regs(argc);
        for (i, id) in args.iter().enumerate() {
            let arg = self.ast.get_node_in_sub_range(id);
            if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                self.compile_expr_into(e, args_start + i as u16)?;
            } else if self.is_fast() {
                return Err(CompileFailure::Bail);
            }
        }
        Ok((args_start, argc))
    }

    fn args_may_write_local_reg(&self, args: SubRange<Argument<B>>) -> bool {
        args.iter().any(
            |id| match self.ast.argument_data(self.ast.get_node_in_sub_range(id)) {
                ArgumentData::Expr(e) => self.expr_may_write_local_reg(e),
                ArgumentData::SpreadElement(_) => true,
            },
        )
    }

    fn compile_call(&mut self, call: CallExpression<B>, dst: u16) -> CompileResult {
        let callee = call.callee(self.ast);
        if self.is_fast()
            && let ExprData::IdentifierReference(ident) = self.ast.expr_data(callee)
            && self.ast.get_utf8(ident.name(self.ast)) == "eval"
        {
            return Err(CompileFailure::Bail);
        }
        let args = call.arguments(self.ast);
        let has_spread = args.iter().any(|id| {
            matches!(
                self.ast.argument_data(self.ast.get_node_in_sub_range(id)),
                ArgumentData::SpreadElement(_)
            )
        });

        // `super(...)` constructor call
        if matches!(self.ast.expr_data(callee), ExprData::Super(_)) {
            let save = self.cur().next_reg;
            // A constructor that keeps `this` in its `<this>` binding, and its arrow functions,
            // call the superclass through the synthetic bindings of the constructor. The VM
            // then also stores `this` in that binding, before the field initializers run.
            let ctor_fn_var = self
                .enclosing_derived_ctor()
                .and_then(|b| b.derived_ctor_fn_var().map(str::to_owned));
            let from_func = ctor_fn_var.map(|fn_var| {
                let func = self.cur_mut().alloc_regs(2);
                self.emit_load_lexical_var(func, &fn_var);
                self.emit_load_lexical_var(func + 1, "<new.target>");
                func
            });
            let emit_super_call = |this: &mut Self, args_start: u16, argc: u16| {
                if let Some(func) = from_func {
                    this.cur_mut().emit(Instr::SuperCallFrom {
                        dst,
                        func,
                        args_start,
                        argc,
                    });
                } else {
                    this.cur_mut().emit(Instr::SuperCall {
                        dst,
                        args_start,
                        argc,
                    });
                }
            };
            if has_spread {
                let arr_reg = self.cur_mut().alloc_reg();
                self.cur_mut().emit(Instr::NewArray {
                    dst: arr_reg,
                    start: 0,
                    count: 0,
                });
                let tmp = self.cur_mut().alloc_reg();
                for id in args.iter() {
                    let arg = self.ast.get_node_in_sub_range(id);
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
                emit_super_call(self, arr_reg, u16::MAX);
            } else {
                let (args_start, argc) = self.compile_call_args(args)?;
                emit_super_call(self, args_start, argc);
            }
            self.cur_mut().next_reg = save;
            return Ok(());
        }

        // Spread call path
        if has_spread {
            let save = self.cur().next_reg;
            let this_reg = self.cur_mut().alloc_reg();
            let callee_reg = self.cur_mut().alloc_reg();
            if let ExprData::MemberExpression(mem) = self.ast.expr_data(callee) {
                self.compile_member_callee(mem, this_reg, callee_reg)?;
            } else if !self.compile_with_callee(callee, callee_reg, this_reg) {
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
            for id in args.iter() {
                let arg = self.ast.get_node_in_sub_range(id);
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
        if !self.known_functions.is_empty()
            && !call.optional(self.ast)
            // A call of the function binding takes the callee before it evaluates the
            // arguments, so an argument that calls code cannot be allowed to replace it.
            && !self.args_may_call(args)
            && let ExprData::IdentifierReference(ident) = self.ast.expr_data(callee)
        {
            let name = self.ast.get_utf8(ident.name(self.ast));
            if self.resolve_variable(name).is_none() && !self.with_applies(name) {
                let known_proto = match &self.semantic {
                    SemanticData::Fast(_) => self.known_functions.get_by_name(name),
                    SemanticData::Full { semantic, .. } => semantic
                        .reference_of(ident.node_id().into_raw())
                        .and_then(|rid| {
                            semantic
                                .reference_candidates(rid)
                                .find_map(|sid| self.known_functions.get_by_sym(sid))
                        })
                        .or_else(|| self.known_functions.get_by_name(name)),
                };
                if let Some(proto_id) = known_proto {
                    let save = self.cur().next_reg;
                    let (args_start, argc) = self.compile_call_args(args)?;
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
            && !matches!(self.ast.expr_data(mem.object(self.ast)), ExprData::Super(_))
            && !mem.computed(self.ast)
            && !mem.optional(self.ast)
            && !call.optional(self.ast)
            && let Some(key_name) = self.static_property_key_name(mem.property(self.ast))
        {
            let save = self.cur().next_reg;
            // A write to the local in an argument, as in `a.concat(a = [2])`, must not change
            // the receiver.
            let obj_reg = self
                .compile_operand_kept(mem.object(self.ast), |c| c.args_may_write_local_reg(args))?;
            let (args_start, argc) = self.compile_call_args(args)?;
            let key_id = self.intern_cow(key_name);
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

        // Member call preserving `this` (`super.m(...)`, `obj.#m(...)`, `obj[k](...)`, `obj?.m(...)`)
        if let ExprData::MemberExpression(mem) = self.ast.expr_data(callee) {
            let save = self.cur().next_reg;
            let this_reg = self.cur_mut().alloc_reg();
            let callee_reg = self.cur_mut().alloc_reg();
            self.compile_member_callee(mem, this_reg, callee_reg)?;
            let (args_start, argc) = self.compile_call_args(args)?;
            self.cur_mut().emit(Instr::CallWithThis {
                dst,
                callee: callee_reg,
                this_reg,
                args_start,
                argc,
            });
            self.cur_mut().next_reg = save;
            return Ok(());
        }

        // Possible direct eval: the runtime checks that the callee is `%eval%`.
        if !has_spread
            && !call.optional(self.ast)
            && let ExprData::IdentifierReference(ident) = self.ast.expr_data(callee)
            && self.ast.get_utf8(ident.name(self.ast)) == "eval"
        {
            let mut eval_ctx = self.direct_eval_context(ident);
            eval_ctx.bindings = self.eval_bindings_in_scope();
            if self.is_fast() && (!eval_ctx.bindings.is_empty() || self.fn_stack.len() > 1) {
                // The fast path does not capture the bindings that the eval code can access,
                // and it does not bind `arguments`.
                return Err(CompileFailure::Bail);
            }
            let ctx = self.intern_cow(Cow::Owned(eval_ctx.encode()));
            let save = self.cur().next_reg;
            let callee_reg = self.cur_mut().alloc_reg();
            self.compile_expr_into(callee, callee_reg)?;
            // The environment closure is the first argument.
            let env_reg = if eval_ctx.bindings.is_empty() {
                None
            } else {
                let env_reg = self.cur_mut().alloc_reg();
                self.emit_eval_environment(&eval_ctx.bindings, env_reg);
                Some(env_reg)
            };
            let (mut args_start, mut argc) = self.compile_call_args(args)?;
            if let Some(env_reg) = env_reg {
                debug_assert!(argc == 0 || args_start == env_reg + 1);
                args_start = env_reg;
                argc += 1;
            }
            self.cur_mut().emit(Instr::DirectEval {
                dst,
                callee: callee_reg,
                args_start,
                argc,
                ctx,
            });
            self.cur_mut().next_reg = save;
            return Ok(());
        }

        // General call path
        let save = self.cur().next_reg;
        let (callee_reg, with_this) = if let ExprData::IdentifierReference(ident) =
            self.ast.expr_data(callee)
            && self.with_applies(self.ast.get_utf8(ident.name(self.ast)))
        {
            let callee_reg = self.cur_mut().alloc_reg();
            let this_reg = self.cur_mut().alloc_reg();
            self.compile_with_callee(callee, callee_reg, this_reg);
            (callee_reg, Some(this_reg))
        } else {
            let callee_reg =
                self.compile_operand_kept(callee, |c| c.args_may_write_local_reg(args))?;
            (callee_reg, None)
        };
        let opt_jump = if call.optional(self.ast) {
            self.cur_mut().emit(Instr::LoadUndef { dst });
            Some(self.cur_mut().emit(Instr::JumpIfNullish {
                val: callee_reg,
                target: 0,
            }))
        } else {
            None
        };

        let (args_start, argc) = self.compile_call_args(args)?;
        if let Some(this_reg) = with_this {
            self.cur_mut().emit(Instr::CallWithThis {
                dst,
                callee: callee_reg,
                this_reg,
                args_start,
                argc,
            });
        } else {
            self.cur_mut().emit(Instr::Call {
                dst,
                callee: callee_reg,
                args_start,
                argc,
            });
        }
        if let Some(jp) = opt_jump {
            let after = self.cur().current_pc();
            self.cur_mut().patch_jump(jp, after);
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Returns the bindings that the code of a direct eval call at the current position can
    /// access, from the outermost to the innermost: the local bindings of the functions that
    /// are being compiled, and their variable objects.
    fn eval_bindings_in_scope(&self) -> Vec<EvalBinding> {
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        let mut bindings = Vec::new();
        let last = self.fn_stack.len() - 1;
        for (fn_idx, fb) in self.fn_stack.iter().enumerate().rev() {
            let param_env = fb.cold().and_then(|c| c.param_env_locals);
            for (local_idx, binding) in fb.locals.iter().enumerate().rev() {
                let name = binding.name.as_ref();
                let kind = if name.starts_with("%evalvars") {
                    EvalBindingKind::VarObject
                } else if !is_identifier_name(name) || !seen.insert(name) {
                    continue;
                } else {
                    match binding.kind {
                        BindingKind::Mutable => EvalBindingKind::Mutable,
                        BindingKind::Const => EvalBindingKind::Const,
                        BindingKind::FunctionName => EvalBindingKind::FunctionName,
                    }
                };
                // A binding in a register has no cell to share.
                if matches!(binding.storage, VarStorage::LocalReg(_)) {
                    continue;
                }
                // The bindings of the main function of eval code are the bindings around its
                // call: their scope depths are their levels.
                let (level, own, param) =
                    if fn_idx == 0 && binding.scope_depth <= self.eval_level_base {
                        // The imported bindings belong to the function of the outer call, not
                        // to a function that this code defines.
                        (
                            binding.scope_depth,
                            fn_idx == last && self.eval_own_names.iter().any(|n| n == name),
                            fb.cold()
                                .is_some_and(|c| c.param_env_names.iter().any(|n| n == name)),
                        )
                    } else {
                        let in_function = fn_idx != 0 && binding.scope_depth == 0;
                        let param = in_function
                            && kind != EvalBindingKind::VarObject
                            && param_env.is_some_and(|count| local_idx < count);
                        (
                            self.eval_level_base + fn_idx as u32 + 1,
                            fn_idx == last && in_function && !param,
                            param,
                        )
                    };
                let exports = if fn_idx != 0 || kind == EvalBindingKind::VarObject {
                    Vec::new()
                } else if binding.scope_depth <= self.eval_level_base {
                    self.eval_exports.get(name).cloned().unwrap_or_default()
                } else if self.is_module && binding.scope_depth == 1 {
                    self.cold
                        .as_deref()
                        .and_then(|c| c.exported_locals.get(name))
                        .map(|names| names.iter().map(|n| n.to_string()).collect())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                bindings.push(EvalBinding {
                    name: name.to_owned(),
                    kind,
                    level,
                    own,
                    param,
                    exports,
                });
            }
        }
        bindings.reverse();
        bindings
    }

    /// Emits code that writes to `dst` a closure whose upvalues are the cells of `bindings`,
    /// which [`Self::eval_bindings_in_scope`] returned.
    fn emit_eval_environment(&mut self, bindings: &[EvalBinding], dst: u16) {
        let proto_id = self.reserve_proto();
        let name_str = self.intern_str("");
        self.push_builder(name_str, 0, false, true, false);
        for binding in bindings {
            let storage = self.resolve_variable_untracked(&binding.name);
            debug_assert!(matches!(storage, Some(VarStorage::Upvalue(_))));
        }
        let undef = self.cur_mut().alloc_reg();
        self.cur_mut().emit(Instr::LoadUndef { dst: undef });
        self.cur_mut().emit(Instr::Return { val: undef });
        let proto = self.pop_builder();
        self.functions[proto_id as usize] = proto;
        self.cur_mut().emit(Instr::MakeClosure { dst, proto_id });
    }

    /// Computes the static context of a direct eval call whose callee is `ident`.
    fn direct_eval_context(&self, ident: IdentifierReference<B>) -> DirectEvalContext {
        let in_class_field_initializer = self
            .fn_stack
            .iter()
            .rev()
            .find(|b| !b.is_arrow)
            .is_some_and(|b| b.is_field_init);
        let mut ctx = DirectEvalContext {
            in_class_field_initializer,
            // The variable object of a function holds the `var` bindings of non-strict eval
            // code.
            function_var_env: self.cur().cold().is_some_and(|c| c.eval_vars.is_some()),
            ..DirectEvalContext::default()
        };
        let SemanticData::Full {
            semantic, raw_ast, ..
        } = &self.semantic
        else {
            return ctx;
        };
        let Some(ref_id) = semantic.reference_of(ident.node_id().into_raw()) else {
            return ctx;
        };
        let mut scope_id = semantic.reference(ref_id).scope;
        ctx.strict = semantic.scope(scope_id).flags.strict;
        if ctx.strict {
            ctx.function_var_env = false;
            // Strict eval code has its own variable environment.
            return ctx;
        }
        let in_formal_params = self.cur().in_formal_params;
        let mut names: Vec<String> = Vec::new();
        let mut push_names = |scope_id: ScopeId, filter: &dyn Fn(SymbolFlags) -> bool| {
            for sym_id in semantic.bindings(scope_id) {
                let symbol = semantic.symbol(sym_id);
                if filter(symbol.flags)
                    && let Some(name) = raw_ast.get_wtf8(symbol.name).as_str()
                {
                    names.push(name.to_owned());
                }
            }
        };
        let is_lexical = |flags: SymbolFlags| {
            flags.intersects(SymbolFlags::BLOCK_SCOPED_VAR | SymbolFlags::CLASS)
        };
        // Walk the environments from the call's lexical environment out to its variable
        // environment (ECMA-262 EvalDeclarationInstantiation step 3.d).
        loop {
            let scope = semantic.scope(scope_id);
            match scope.kind {
                // Annex B.3.4: a `var` may redeclare a catch parameter.
                ScopeKind::Block => {
                    push_names(scope_id, &|flags| !flags.contains(SymbolFlags::CATCH_VAR));
                }
                ScopeKind::With | ScopeKind::ClassDecorator => {}
                ScopeKind::Function if in_formal_params => {
                    // The parameter environment of a function with parameter expressions
                    // (FunctionDeclarationInstantiation step 20) holds the parameters and the
                    // `arguments` object of a non-arrow function.
                    push_names(scope_id, &|flags| flags.contains(SymbolFlags::PARAMETER));
                    if scope.flags.arguments_barrier {
                        names.push("arguments".to_owned());
                    }
                    break;
                }
                ScopeKind::Function | ScopeKind::FunctionBody | ScopeKind::Global => {
                    // Top-level lexical declarations of a non-strict function body or a
                    // script are in an environment inside the variable environment.
                    push_names(scope_id, &is_lexical);
                    break;
                }
                // A class field initializer is its own variable environment; for other class
                // elements, the outer environments are not checked.
                _ => break,
            }
            match scope.parent {
                Some(parent) => scope_id = parent,
                None => break,
            }
        }
        names.sort_unstable();
        names.dedup();
        ctx.lexical_names = names;
        ctx
    }

    fn compile_new(&mut self, new_expr: NewExpression<B>, dst: u16) -> CompileResult {
        let save = self.cur().next_reg;
        let args = new_expr.arguments(self.ast);
        let callee_reg = self.compile_operand_kept(new_expr.callee(self.ast), |c| {
            c.args_may_write_local_reg(args)
        })?;

        let has_spread = args.iter().any(|id| {
            matches!(
                self.ast.argument_data(self.ast.get_node_in_sub_range(id)),
                ArgumentData::SpreadElement(_)
            )
        });
        if has_spread {
            let arr_reg = self.cur_mut().alloc_reg();
            self.cur_mut().emit(Instr::NewArray {
                dst: arr_reg,
                start: 0,
                count: 0,
            });
            let tmp = self.cur_mut().alloc_reg();
            for id in args.iter() {
                let arg = self.ast.get_node_in_sub_range(id);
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
            self.cur_mut().emit(Instr::ConstructSpread {
                dst,
                callee: callee_reg,
                args_arr: arr_reg,
            });
            self.cur_mut().next_reg = save;
            return Ok(());
        }
        let (args_start, argc) = self.compile_call_args(args)?;
        self.cur_mut().emit(Instr::Construct {
            dst,
            callee: callee_reg,
            args_start,
            argc,
        });
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn compile_array_literal(&mut self, arr: ArrayExpression<B>, dst: u16) -> CompileResult {
        let elements = arr.elements(self.ast);
        let has_spread = elements.iter().any(|id| {
            self.ast.get_node_in_sub_range(id).is_some_and(|a| {
                matches!(self.ast.argument_data(a), ArgumentData::SpreadElement(_))
            })
        });

        let save = self.cur().next_reg;
        if !has_spread && elements.len() <= 32 {
            let count = elements.len() as u16;
            let start = self.cur_mut().alloc_regs(count);
            let mut has_elision = false;
            for (i, id) in elements.iter().enumerate() {
                let el = self.ast.get_node_in_sub_range(id);
                match el {
                    Some(arg) => {
                        if let ArgumentData::Expr(e) = self.ast.argument_data(arg) {
                            self.compile_expr_into(e, start + i as u16)?;
                        }
                    }
                    None => {
                        has_elision = true;
                        self.cur_mut().emit(Instr::LoadUndef {
                            dst: start + i as u16,
                        });
                    }
                }
            }
            self.cur_mut().emit(Instr::NewArray { dst, start, count });
            if has_elision {
                // An elision leaves a hole: the array has no own property at that index.
                let index = self.cur_mut().alloc_reg();
                let deleted = self.cur_mut().alloc_reg();
                for (i, id) in elements.iter().enumerate() {
                    if self.ast.get_node_in_sub_range(id).is_none() {
                        self.cur_mut().emit(Instr::LoadInt {
                            dst: index,
                            imm: i as i32,
                        });
                        self.cur_mut().emit(Instr::DeleteElem {
                            dst: deleted,
                            obj: dst,
                            key: index,
                        });
                    }
                }
            }
        } else {
            self.cur_mut().emit(Instr::NewArray {
                dst,
                start: 0,
                count: 0,
            });
            let tmp = self.cur_mut().alloc_reg();
            for id in elements.iter() {
                let el = self.ast.get_node_in_sub_range(id);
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
                        // An elision only increases `length`, which leaves a hole.
                        let length = self.intern_str("length");
                        let ic = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(Instr::GetProp {
                            dst: tmp,
                            obj: dst,
                            key: length,
                            ic,
                        });
                        self.cur_mut().emit(Instr::Inc { reg: tmp });
                        let ic = self.cur_mut().alloc_ic();
                        self.cur_mut().emit(Instr::SetProp {
                            obj: dst,
                            key: length,
                            val: tmp,
                            ic,
                        });
                    }
                }
            }
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    fn compile_object_literal(&mut self, obj: ObjectExpression<B>, dst: u16) -> CompileResult {
        let props = obj.properties(self.ast);

        self.cur_mut().emit(Instr::NewObject {
            dst,
            cap: props.len().min(u16::MAX as usize) as u16,
        });

        let save = self.cur().next_reg;
        for id in props.iter() {
            let prop = self.ast.get_node_in_sub_range(id);
            match self.ast.object_property_kind_data(prop) {
                ObjectPropertyKindData::SpreadElement(sp) => {
                    let src = self.compile_operand(sp.argument(self.ast))?;
                    self.cur_mut().emit(Instr::ObjectSpread { obj: dst, src });
                    self.cur_mut().next_reg = save;
                }
                ObjectPropertyKindData::ObjectProperty(p) => {
                    let kind = p.kind(self.ast);
                    let key = p.key(self.ast);
                    let computed = p.computed(self.ast);
                    let static_key = if computed {
                        None
                    } else if let PropertyKeyData::Expr(e) = self.ast.property_key_data(key)
                        && let ExprData::StringLiteral(s) = self.ast.expr_data(e)
                    {
                        // A lone surrogate needs the exact string literal path.
                        self.ast
                            .get_wtf8(s.value(self.ast))
                            .as_str()
                            .map(Cow::Borrowed)
                    } else {
                        self.static_property_key_name(key)
                    };
                    // `__proto__: value` sets the prototype and does not name `value`.
                    let is_proto_setter = kind == PropertyKind::Init
                        && !p.method(self.ast)
                        && !p.shorthand(self.ast)
                        && static_key.as_deref() == Some("__proto__");
                    if is_proto_setter && self.is_fast() {
                        return Err(CompileFailure::Bail);
                    }
                    let val_expr = p.value(self.ast);
                    if kind == PropertyKind::Init
                        && !p.method(self.ast)
                        && !is_proto_setter
                        && self.anonymous_fn_def(val_expr).is_none()
                        && let Some(kname) = static_key
                    {
                        let val = self.compile_operand(val_expr)?;
                        let key_id = self.intern_cow(kname);
                        self.cur_mut().emit(Instr::DefineOwnProp {
                            obj: dst,
                            key: key_id,
                            val,
                        });
                        self.cur_mut().next_reg = save;
                        continue;
                    }
                    let val_reg = self.cur_mut().alloc_reg();
                    // Evaluate a computed key before the value (ECMA-262 PropertyDefinitionEvaluation).
                    let key_reg = if static_key.is_none() {
                        let key_reg = self.cur_mut().alloc_reg();
                        self.compile_property_key_expr(key, key_reg)?;
                        // ECMA-262 PropertyDefinitionEvaluation converts the key with
                        // ToPropertyKey before it evaluates the value.
                        self.cur_mut().emit(Instr::ToPropKey {
                            dst: key_reg,
                            src: key_reg,
                        });
                        Some(key_reg)
                    } else {
                        None
                    };
                    let (prefix, prefix_op) = match kind {
                        PropertyKind::Get => ("get ", FN_NAME_PREFIX_GET),
                        PropertyKind::Set => ("set ", FN_NAME_PREFIX_SET),
                        _ => ("", FN_NAME_PREFIX_NONE),
                    };
                    let fn_name = match (&static_key, key_reg) {
                        _ if is_proto_setter => None,
                        (Some(k), _) if prefix.is_empty() => Some(FnName::Static(k.clone())),
                        (Some(k), _) => Some(FnName::Static(Cow::Owned(format!("{prefix}{k}")))),
                        (None, Some(reg)) => Some(FnName::Key {
                            reg,
                            prefix: prefix_op,
                        }),
                        (None, None) => None,
                    };
                    self.compile_named_expr_into(val_expr, val_reg, fn_name)?;
                    if p.method(self.ast) || kind != PropertyKind::Init {
                        self.mark_closure_method(val_reg, self.ast.span(p.node_id()));
                    }
                    // A method, getter, or setter uses the object as its [[HomeObject]], so that
                    // `super` in its body refers to the prototype of the object. Only a function
                    // that uses a `super` property observes its [[HomeObject]].
                    if (p.method(self.ast) || kind != PropertyKind::Init)
                        && self.closure_uses_super_property(val_reg)
                    {
                        self.cur_mut().emit(Instr::SetHomeObject {
                            func: val_reg,
                            home: dst,
                        });
                    }
                    if kind == PropertyKind::Get || kind == PropertyKind::Set {
                        let key_reg = match (key_reg, static_key) {
                            (Some(key_reg), _) => key_reg,
                            (None, Some(kname)) => {
                                let key_reg = self.cur_mut().alloc_reg();
                                let sid = self.intern_cow(kname);
                                let cid = self.add_const(ConstValue::Str(sid));
                                self.cur_mut().emit(Instr::LoadConst {
                                    dst: key_reg,
                                    idx: cid,
                                });
                                key_reg
                            }
                            (None, None) => unreachable!("a non-static key is in a register"),
                        };
                        self.cur_mut().emit(Instr::DefineAccessor {
                            obj: dst,
                            key: key_reg,
                            func: val_reg,
                            is_setter: kind == PropertyKind::Set,
                        });
                    } else if is_proto_setter {
                        // Annex B `__proto__: value` (ECMA-262 PropertyDefinitionEvaluation).
                        self.cur_mut().emit(Instr::SetProto {
                            obj: dst,
                            proto: val_reg,
                        });
                    } else if let Some(key_reg) = key_reg {
                        self.cur_mut().emit(Instr::DefineDataProp {
                            obj: dst,
                            key: key_reg,
                            val: val_reg,
                        });
                    } else if let Some(kname) = static_key {
                        let key_id = self.intern_cow(kname);
                        self.cur_mut().emit(Instr::DefineOwnProp {
                            obj: dst,
                            key: key_id,
                            val: val_reg,
                        });
                    }
                    self.cur_mut().next_reg = save;
                }
            }
        }
        self.cur_mut().next_reg = save;
        Ok(())
    }

    /// Marks the function of the closure that the current function last created in `reg`
    /// as a method, getter, or setter of an object literal. The source text of the function
    /// is the property `span`.
    fn mark_closure_method(&mut self, reg: u16, span: Span) {
        let proto_id = self.cur().code.iter().rev().find_map(|instr| match *instr {
            Instr::MakeClosure { dst, proto_id } if dst == reg => Some(proto_id),
            _ => None,
        });
        if let Some(proto_id) = proto_id {
            self.functions[proto_id as usize].is_method = true;
            self.set_function_source(proto_id, span);
        }
    }

    /// Returns the source range of the method, getter, or setter `md`. Its source text omits
    /// the `static` keyword (ECMA-262 MethodDefinition).
    fn method_source_span(&self, md: MethodDefinition<B>) -> Span {
        let span = self.ast.span(md.node_id());
        if !md.r#static(self.ast) {
            return span;
        }
        let Some(text) = self.source.get(span.start as usize..span.end as usize) else {
            return span;
        };
        let mut rest = text.strip_prefix("static").unwrap_or(text);
        loop {
            let trimmed = rest.trim_start();
            rest = if let Some(comment) = trimmed.strip_prefix("//") {
                comment.trim_start_matches(|c| !matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}'))
            } else if let Some(comment) = trimmed.strip_prefix("/*") {
                comment.split_once("*/").map_or("", |(_, tail)| tail)
            } else {
                rest = trimmed;
                break;
            };
        }
        Span::new(span.end - rest.len() as u32, span.end)
    }

    /// Returns `true` if the closure that the current function last created in `reg` uses a
    /// `super` property, directly or through a nested arrow function.
    fn closure_uses_super_property(&self, reg: u16) -> bool {
        fn uses_super(functions: &[FunctionProto], proto_id: u32) -> bool {
            functions[proto_id as usize]
                .code
                .iter()
                .any(|instr| match *instr {
                    Instr::GetSuperProp { .. }
                    | Instr::GetSuperElem { .. }
                    | Instr::GetSuperBase { .. } => true,
                    Instr::MakeClosure { proto_id, .. } => {
                        functions[proto_id as usize].is_arrow && uses_super(functions, proto_id)
                    }
                    _ => false,
                })
        }
        self.cur()
            .code
            .iter()
            .rev()
            .find_map(|instr| match *instr {
                Instr::MakeClosure { dst, proto_id } if dst == reg => Some(proto_id),
                _ => None,
            })
            .is_some_and(|proto_id| uses_super(&self.functions, proto_id))
    }

    fn static_property_key_name(&self, key: PropertyKey<B>) -> Option<Cow<'a, str>> {
        match self.ast.property_key_data(key) {
            PropertyKeyData::IdentifierName(id) => {
                Some(Cow::Borrowed(self.ast.get_utf8(id.name(self.ast))))
            }
            PropertyKeyData::Expr(e) => match self.ast.expr_data(e) {
                ExprData::StringLiteral(s) => {
                    Some(self.ast.get_wtf8(s.value(self.ast)).to_string_lossy())
                }
                ExprData::NumericLiteral(n) => {
                    Some(Cow::Owned(sje_value::format_js_number(n.value(self.ast))))
                }
                ExprData::BigIntLiteral(bi) => {
                    bi.value(self.ast).map(|v| Cow::Owned(v.to_string()))
                }
                _ => None,
            },
        }
    }

    fn compile_property_key_expr(&mut self, key: PropertyKey<B>, dst: u16) -> CompileResult {
        match self.ast.property_key_data(key) {
            PropertyKeyData::IdentifierName(id) => {
                let s = self.ast.get_utf8(id.name(self.ast));
                let sid = self.intern_str(s);
                let cid = self.add_const(ConstValue::Str(sid));
                self.cur_mut().emit(Instr::LoadConst { dst, idx: cid });
                Ok(())
            }
            PropertyKeyData::Expr(e) => self.compile_expr_into(e, dst),
        }
    }

    fn compile_property_key_operand(&mut self, key: PropertyKey<B>) -> CompileResult<u16> {
        match self.ast.property_key_data(key) {
            PropertyKeyData::Expr(e) => self.compile_operand(e),
            PropertyKeyData::IdentifierName(_) => {
                let key_reg = self.cur_mut().alloc_reg();
                self.compile_property_key_expr(key, key_reg)?;
                Ok(key_reg)
            }
        }
    }
}

struct ScopeFnCache {
    inline: [Option<ScopeId>; 64],
    overflow: Vec<Option<ScopeId>>,
}

impl ScopeFnCache {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [None; 64],
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn resolve(&mut self, semantic: &Semantic<'_>, scope_id: ScopeId) -> ScopeId {
        let idx = scope_id.index();
        if idx < self.inline.len() {
            if let Some(cached) = self.inline[idx] {
                return cached;
            }
            let res = self.compute(semantic, scope_id);
            self.inline[idx] = Some(res);
            res
        } else {
            let off = idx - self.inline.len();
            if let Some(&Some(cached)) = self.overflow.get(off) {
                return cached;
            }
            let res = self.compute(semantic, scope_id);
            if off >= self.overflow.len() {
                self.overflow.resize(off + 1, None);
            }
            self.overflow[off] = Some(res);
            res
        }
    }

    fn compute(&self, semantic: &Semantic<'_>, mut scope_id: ScopeId) -> ScopeId {
        loop {
            let idx = scope_id.index();
            if idx < self.inline.len() {
                if let Some(cached) = self.inline[idx] {
                    return cached;
                }
            } else if let Some(&Some(cached)) = self.overflow.get(idx - self.inline.len()) {
                return cached;
            }
            let scope = semantic.scope(scope_id);
            // The separate body scope of a function with parameter expressions
            // (`ScopeKind::FunctionBody`) is compiled into the same function as its
            // parameters, so a body reference to a parameter is not a capture.
            if (scope.kind.is_hoist_target()
                && scope.kind != swc_next_ecma_semantic::scope::ScopeKind::FunctionBody)
                || scope.kind == swc_next_ecma_semantic::scope::ScopeKind::Class
            {
                return scope_id;
            }
            match scope.parent {
                Some(parent) => scope_id = parent,
                None => return scope_id,
            }
        }
    }
}

/// Returns whether code at a reference in `scope`, which follows `pos` in the source, can run
/// before evaluation reaches `pos` in the enclosing scope `outer`.
///
/// Such code is in a function inside `outer`. The outermost of these functions is created at
/// its position in the source, after `pos`, unless it is a function declaration. A function
/// declaration is created when the scope that contains it is entered, which can be before
/// `pos`.
fn runs_before(
    semantic: &Semantic<'_>,
    ast: &Ast<'_>,
    mut scope: ScopeId,
    outer: ScopeId,
    pos: u32,
) -> bool {
    let mut outermost_fn = None;
    while scope != outer {
        let data = semantic.scope(scope);
        let Some(parent) = data.parent else {
            break;
        };
        if data.kind == ScopeKind::Function {
            outermost_fn = Some((data.node, parent));
        }
        scope = parent;
    }
    let Some((node, parent)) = outermost_fn else {
        return false;
    };
    ast.node_kind(node) == NodeKind::Function
        // SAFETY: The node kind of `node` is `Function`.
        && unsafe { Function::from_node_id_unchecked(node) }.function_type(ast)
            == FunctionType::FunctionDeclaration
        && ast.span(semantic.scope(parent).node).start < pos
}

/// Finds a `super(...)` call in an arrow function of a class constructor, outside nested
/// non-arrow functions and classes.
struct ArrowSuperCallFinder<'a, B> {
    ast: &'a Ast<'a, B>,
    arrow_depth: u32,
    found: bool,
}

impl<'a, B: Copy> ArrowSuperCallFinder<'a, B> {
    fn find(ast: &'a Ast<'a, B>, ctor: Function<B>) -> bool {
        let mut finder = Self {
            ast,
            arrow_depth: 0,
            found: false,
        };
        <Function<B> as VisitWith<'a, Self, B>>::visit_children_with(ctor, &mut finder);
        finder.found
    }
}

impl<'a, B: Copy> Visit<'a, B> for ArrowSuperCallFinder<'a, B> {
    const VISIT_TS_TYPES: bool = false;

    fn ast(&self) -> &Ast<'a, B> {
        self.ast
    }

    fn visit_function(&mut self, _node: Function<B>) {}

    fn visit_class(&mut self, _node: Class<B>) {}

    fn visit_arrow_function_expression(&mut self, node: ArrowFunctionExpression<B>) {
        self.arrow_depth += 1;
        <ArrowFunctionExpression<B> as VisitWith<'a, Self, B>>::visit_children_with(node, self);
        self.arrow_depth -= 1;
    }

    fn visit_call_expression(&mut self, node: CallExpression<B>) {
        if self.found {
            return;
        }
        if self.arrow_depth > 0
            && matches!(
                self.ast.expr_data(node.callee(self.ast)),
                ExprData::Super(_)
            )
        {
            self.found = true;
            return;
        }
        <CallExpression<B> as VisitWith<'a, Self, B>>::visit_children_with(node, self);
    }
}

/// Uses SWC Next's [`Semantic`] scope & reference graph to detect every symbol
/// referenced across a function boundary so non-captured locals stay in flat
/// registers, and reports whether the program contains any hoisting `var`
/// declaration. Unless `local_top_level` is set, the top-level function, class,
/// `let`, and `const` declarations of a script bind globals and are skipped.
fn analyze_symbols(
    semantic: &Semantic<'_>,
    raw_ast: &Ast<'_>,
    local_top_level: bool,
) -> (CapturedSymbols, bool, bool) {
    let mut captured = CapturedSymbols::new();
    let mut has_any_var = false;
    let mut scope_cache = ScopeFnCache::new();

    for entry in semantic.iter_symbols() {
        let flags = entry.symbol.flags;
        if flags.is_hoisting_var() {
            has_any_var = true;
        }
        let sym_id = entry.id;
        let uses = semantic.uses(sym_id);
        if uses.is_empty() {
            continue;
        }
        let decl_scope = semantic.scope_of_symbol(sym_id);
        if !local_top_level
            && decl_scope == ScopeId::ROOT
            && ((flags.contains(SymbolFlags::FUNCTION)
                && !flags.contains(SymbolFlags::FUNCTION_SCOPED_VAR))
                || flags.contains(SymbolFlags::CLASS)
                || flags.contains(SymbolFlags::BLOCK_SCOPED_VAR))
        {
            // Top-level script `function`, `class`, `let`, and `const` declarations
            // always bind to globals (`SetGlobal`), never to local upvalue cells.
            continue;
        }
        let mut decl_fn = None;
        for &ref_id in uses {
            let ref_scope = semantic.reference(ref_id).scope;
            if ref_scope == decl_scope {
                continue;
            }
            let dfn = *decl_fn.get_or_insert_with(|| scope_cache.resolve(semantic, decl_scope));
            let ref_fn = scope_cache.resolve(semantic, ref_scope);
            if ref_fn != dfn {
                captured.insert(sym_id);
                break;
            }
        }
    }
    let has_eval_ref =
        capture_eval_visible_symbols(semantic, raw_ast, local_top_level, &mut captured);
    (captured, has_any_var, has_eval_ref)
}

/// Whether `name` is the name of a source identifier, not of a hidden binding of the compiler.
fn is_identifier_name(name: &str) -> bool {
    name.chars()
        .next()
        .is_some_and(|c| c == '$' || c == '_' || c.is_alphabetic())
}

/// Marks as captured the symbols that the code of a direct eval call can access. The call
/// passes the cells of these bindings to the eval code, so they cannot be in registers.
/// Returns whether the code references an identifier named `eval`.
fn capture_eval_visible_symbols(
    semantic: &Semantic<'_>,
    raw_ast: &Ast<'_>,
    local_top_level: bool,
    captured: &mut CapturedSymbols,
) -> bool {
    let mut visited: FxHashSet<ScopeId> = FxHashSet::default();
    let mut has_eval_ref = false;
    for entry in semantic.iter_references() {
        if raw_ast.get_utf8(entry.reference.name) != "eval" {
            continue;
        }
        has_eval_ref = true;
        let mut scope = Some(entry.reference.scope);
        while let Some(scope_id) = scope {
            // The outer scopes of a visited scope are already marked.
            if !visited.insert(scope_id) {
                break;
            }
            // The bindings of a script scope are global bindings, not locals.
            if local_top_level || scope_id != ScopeId::ROOT {
                for sym_id in semantic.bindings(scope_id) {
                    captured.insert(sym_id);
                }
            }
            scope = semantic.scope(scope_id).parent;
        }
    }
    has_eval_ref
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn syntax_error_location() {
        fn location(source: &str) -> Option<(String, u32, u32)> {
            let l = compile_source(source, "bad.js").unwrap_err().location?;
            Some((l.filename, l.line, l.column))
        }

        assert_eq!(location("let = ;"), Some(("bad.js".into(), 1, 7)));
        assert_eq!(
            location("\n\r\n\u{2028}let = ;"),
            Some(("bad.js".into(), 4, 7))
        );
        assert_eq!(
            location("'\u{1F600}'; let = ;"),
            Some(("bad.js".into(), 1, 13))
        );

        let module = compile_module_source("export default 1;\nlet = ;", "m.mjs").unwrap_err();
        assert_eq!(
            module.location.map(|l| (l.filename, l.line)),
            Some(("m.mjs".into(), 2))
        );
    }

    #[test]
    fn const_key_preserves_float_bit_patterns() {
        let pos_zero = ConstKey::from_const(&ConstValue::Float(0.0));
        let neg_zero = ConstKey::from_const(&ConstValue::Float(-0.0));
        assert_ne!(pos_zero, neg_zero);

        let nan_a = ConstKey::from_const(&ConstValue::Float(f64::from_bits(0x7ff8_0000_0000_0001)));
        let nan_b = ConstKey::from_const(&ConstValue::Float(f64::from_bits(0x7ff8_0000_0000_0002)));
        assert_ne!(nan_a, nan_b);

        assert_eq!(
            ConstKey::from_const(&ConstValue::Float(-0.0)),
            ConstKey::from_const(&ConstValue::Float(-0.0))
        );
    }

    #[test]
    fn function_source_text() {
        fn sources(src: &str) -> Vec<&str> {
            let module = compile_source(src, "source.js").unwrap();
            assert_eq!(module.source, src);
            let mut texts: Vec<_> = module
                .functions
                .iter()
                .filter(|f| !f.source.is_empty())
                .map(|f| (f.source.start as usize, f.source.end as usize))
                .collect();
            texts.sort();
            texts.into_iter().map(|(s, e)| &src[s..e]).collect()
        }

        assert_eq!(
            sources("function f(a) { return a; }"),
            ["function f(a) { return a; }"]
        );

        assert_eq!(sources("(async (a) => a);"), ["async (a) => a"]);

        assert_eq!(sources("({ async *m() {} });"), ["async *m() {}"]);

        assert_eq!(
            sources("({ get [k]() { return 1; } });"),
            ["get [k]() { return 1; }"]
        );

        assert_eq!(
            sources("class A { m() {} }"),
            ["class A { m() {} }", "m() {}"]
        );

        assert_eq!(
            sources("class A { static s() {} }"),
            ["class A { static s() {} }", "s() {}"]
        );

        assert_eq!(
            sources("class A { static /* c */ async s() {} }"),
            ["class A { static /* c */ async s() {} }", "async s() {}"]
        );

        assert_eq!(
            sources("class A { static static() {} }"),
            ["class A { static static() {} }", "static() {}"]
        );

        assert_eq!(sources("class A extends B {}"), ["class A extends B {}"]);

        assert_eq!(
            sources("function f() { return () => 1; }"),
            ["function f() { return () => 1; }", "() => 1"]
        );

        assert_eq!(
            sources("function f() { return 'é'; }"),
            ["function f() { return 'é'; }"]
        );
    }

    #[test]
    fn typescript_keeps_no_source_text() {
        let module = compile_module_source("function f(a: number) { return a; }", "m.ts").unwrap();
        assert!(module.source.is_empty());
        assert!(module.functions.iter().all(|f| f.source.is_empty()));
    }

    #[test]
    fn coerce_this() {
        fn coerced(module: &CompiledModule) -> usize {
            let count = module
                .functions
                .iter()
                .filter(|f| f.code.first() == Some(&Instr::CoerceThis))
                .count();
            let total = module
                .functions
                .iter()
                .flat_map(|f| &f.code)
                .filter(|i| **i == Instr::CoerceThis)
                .count();
            assert_eq!(count, total);
            count
        }
        fn script(src: &str) -> usize {
            coerced(&compile_source(src, "this.js").unwrap())
        }

        assert_eq!(script("function f() { return this; }"), 1);

        assert_eq!(script("function f() { return () => this; }"), 1);

        assert_eq!(script("function f() { let x; return this; }"), 1);

        assert_eq!(script("({ m() { return super.x; } });"), 1);

        assert_eq!(script("function f() { return 1; }"), 0);

        assert_eq!(script("() => this;"), 0);

        assert_eq!(script("function f() { 'use strict'; return this; }"), 0);

        assert_eq!(script("'use strict';\nfunction f() { return this; }"), 0);

        assert_eq!(
            script("function f() { 'use strict'; return function () { return this; }; }"),
            0
        );

        assert_eq!(
            script(
                "class C { m() { return this; } static n() { return function () { return this; }; } }"
            ),
            0
        );

        let module =
            compile_module_source("export function f() { return this; }", "this.mjs").unwrap();
        assert_eq!(coerced(&module), 0);
    }

    #[test]
    fn temporal_dead_zone_checks() {
        fn checks(src: &str) -> usize {
            let module = compile_module_source(src, "tdz.mjs").unwrap();
            module
                .functions
                .iter()
                .flat_map(|f| &f.code)
                .filter(|i| matches!(i, Instr::CheckTdz { .. }))
                .count()
        }

        assert_eq!(checks("let x = 1; x;"), 0);

        assert_eq!(checks("function f() { const a = 1; return () => a; }"), 0);

        assert_eq!(checks("for (let i = 0; i < 3; i++) { i; }"), 0);

        assert_eq!(checks("for (const x of []) { const f = () => x; }"), 0);

        assert_eq!(
            checks("class C { m() { return new C(); } static n = C; }"),
            0
        );

        assert_eq!(checks("const f = n => (n ? f(n - 1) : 0);"), 0);

        assert_eq!(checks("const o = { m() { return o; }, a: [() => o] };"), 0);

        assert_eq!(checks("let x = 1; { function f() { return x; } }"), 0);

        assert_eq!(checks("function f() { let x = x; }"), 1);

        assert_eq!(checks("const x = (() => x)();"), 1);

        assert_eq!(
            checks("function f() { return g(); function g() { return x; } let x; }"),
            1
        );

        assert_eq!(checks("{ x = 1; let x; }"), 1);

        assert_eq!(checks("class C extends C {}"), 1);

        assert_eq!(checks("switch (0) { case 0: let y; y; }"), 1);

        assert_eq!(checks("for (let x of x);"), 1);
    }

    #[test]
    fn parser_allocator_handles_reentrant_compilation() {
        let outer = with_parser_allocator(|_| compile_source("1 + 2;", "nested.js").unwrap());
        assert_eq!(outer.functions.len(), 1);
    }

    #[test]
    fn string_pool_deduplicates_across_linear_and_spilled_modes() {
        fn compile(src: &str) -> CompiledModule {
            compile_source(src, "strings.js").unwrap()
        }
        fn has_unique_strings(module: &CompiledModule) -> bool {
            let unique: FxHashSet<&str> = module.strings.iter().map(String::as_str).collect();
            unique.len() == module.strings.len()
        }
        fn many_strings_src(count: usize) -> String {
            let mut src = String::from("const o = {");
            for i in 0..count {
                src.push_str(&format!("k{i}: 'v{i}', "));
            }
            src.push_str("};\no.k0 + o.k27 + 'v0' + 'v27';");
            src
        }

        let small = compile("const a = 's0'; const b = 's1'; const c = 's0';");
        assert!(has_unique_strings(&small));
        assert_eq!(
            small.strings.iter().filter(|s| s.as_str() == "s0").count(),
            1
        );

        let spilled = compile(&many_strings_src(28));
        assert!(spilled.strings.len() > STRING_POOL_LINEAR_THRESHOLD);
        assert!(has_unique_strings(&spilled));
        assert_eq!(
            spilled
                .strings
                .iter()
                .filter(|s| s.as_str() == "k0")
                .count(),
            1
        );
        assert_eq!(
            spilled
                .strings
                .iter()
                .filter(|s| s.as_str() == "v27")
                .count(),
            1
        );
    }

    #[test]
    fn known_functions_and_const_globals_spill_past_inline_limit() {
        fn compile(src: &str) -> CompiledModule {
            compile_source(src, "spill.js").unwrap()
        }
        fn many_fns_src(count: usize) -> String {
            let mut src = String::new();
            for i in 0..count {
                src.push_str(&format!("function f{i}() {{ return {i}; }}\n"));
            }
            src.push_str(&format!("f0() + f{}();", count - 1));
            src
        }
        fn many_consts_src(count: usize) -> String {
            let mut src = String::new();
            for i in 0..count {
                src.push_str(&format!("const c{i} = {i};\n"));
            }
            src.push_str(&format!("c0 = 1;\nc{} = 2;", count - 1));
            src
        }

        let fns_mod = compile(&many_fns_src(20));
        assert!(
            fns_mod.functions[0]
                .code
                .iter()
                .any(|i| matches!(i, Instr::CallKnown { proto_id: 1, .. }))
        );
        assert!(
            fns_mod.functions[0]
                .code
                .iter()
                .any(|i| matches!(i, Instr::CallKnown { proto_id: 20, .. }))
        );

        let dup_mod = compile("function dup() { return 1; }\nfunction dup() { return 2; }\ndup();");
        assert!(
            dup_mod.functions[0]
                .code
                .iter()
                .any(|i| matches!(i, Instr::CallKnown { proto_id: 2, .. }))
        );

        let consts_mod = compile(&many_consts_src(20));
        let throws = consts_mod.functions[0]
            .code
            .iter()
            .filter(|i| matches!(i, Instr::ThrowTypeError { .. }))
            .count();
        assert_eq!(throws, 2);
    }

    #[test]
    fn var_hoisting_across_nested_constructs() {
        fn compile(src: &str) -> CompiledModule {
            compile_source(src, "var_hoist.js").unwrap()
        }
        fn has_get_global(proto: &FunctionProto) -> bool {
            proto
                .code
                .iter()
                .any(|i| matches!(i, Instr::GetGlobal { .. }))
        }

        let block_var = compile("function f() { const r = x; { var x = 1; } return r; }");
        assert!(!has_get_global(&block_var.functions[1]));

        let for_var =
            compile("function f() { const r = i; for (var i = 0; i < 1; i++) {} return r; }");
        assert!(!has_get_global(&for_var.functions[1]));

        let destruct_var =
            compile("function f() { const r = a + b; var [a, { b }] = [1, { b: 2 }]; return r; }");
        assert!(!has_get_global(&destruct_var.functions[1]));

        let catch_var = compile("function f() { try {} catch (e) { var e = 1; } return e; }");
        assert!(!has_get_global(&catch_var.functions[1]));

        let esm_var = compile_module_source("export { x };\n{ var x = 1; }", "hoist.mjs").unwrap();
        assert!(esm_var.functions[0].num_local_cells >= 1);
        assert!(
            esm_var.functions[0]
                .code
                .iter()
                .any(|i| matches!(i, Instr::ExportBinding { .. }))
        );
    }

    #[test]
    fn script_top_level_and_block_closure_captures() {
        fn compile(src: &str) -> CompiledModule {
            compile_source(src, "captures.js").unwrap()
        }
        fn overflow_capture_src() -> String {
            let mut src = String::from("function outer() {\n");
            for i in 0..70 {
                src.push_str(&format!("{{ let d{i} = {i}; }}\n"));
            }
            src.push_str("let tail = 1;\nreturn () => tail;\n}");
            src
        }

        let top_lexical = compile("let a = 1; const b = 2;\nfunction f() { return a + b; }");
        assert_eq!(top_lexical.functions[0].num_local_cells, 0);
        assert!(top_lexical.functions[1].upvalues.is_empty());
        assert!(
            top_lexical.functions[1]
                .code
                .iter()
                .any(|i| matches!(i, Instr::GetGlobal { .. }))
        );

        let block_using = compile("{ using r = null; const f = () => r; }");
        assert!(block_using.functions[0].num_local_cells >= 1);
        assert_eq!(block_using.functions[1].upvalues.len(), 1);

        let block_lexical = compile("{ let a = 1; const b = 2; const f = () => a + b; }");
        assert_eq!(block_lexical.functions[0].num_local_cells, 2);
        assert_eq!(block_lexical.functions[1].upvalues.len(), 2);

        let block_var = compile("{ var x = 1; const f = () => x; }");
        assert_eq!(block_var.functions[0].num_local_cells, 0);
        assert!(block_var.functions[1].upvalues.is_empty());
        assert!(
            block_var.functions[1]
                .code
                .iter()
                .any(|i| matches!(i, Instr::GetGlobal { .. }))
        );

        let overflow = compile(&overflow_capture_src());
        assert!(overflow.functions[1].num_local_cells >= 1);
        assert_eq!(overflow.functions[2].upvalues.len(), 1);
    }

    #[test]
    fn fast_analysis_matches_full_semantic_bytecode() {
        fn compile_full_semantic(source: &str) -> Result<CompiledModule, CompileError> {
            let mut module = with_parser_allocator(|allocator| {
                let options = Options {
                    source_type: SourceType::Script,
                    lang: Lang::Js,
                    preserve_parens: false,
                    comments: CommentMode::None,
                    decode_jsx_html_entities: false,
                };
                let parsed = Parser::init(allocator, source, options, NoTokenParserConfig).parse();
                if !parsed.diagnostics.is_empty() {
                    return Err(CompileError::new("SyntaxError"));
                }
                let sem_ret = swc_next_ecma_semantic::analyze(
                    &parsed.ast,
                    AnalyzeOptions {
                        check_syntax: SyntaxChecks::all(),
                    },
                );
                if !sem_ret.diagnostics.is_empty() {
                    return Err(CompileError::new("SyntaxError"));
                }
                let semantic = sem_ret.semantic.semantic();
                // SAFETY: Only handles from this AST are read, and it is not mutated.
                let raw_ast = unsafe { parsed.ast.ast() };
                parsed.ast.with(|ast| {
                    let mut ctx = ModuleCompiler::new(ast, raw_ast, semantic, false, false);
                    ctx.set_source(source);
                    ctx.compile_program(ast.root_program())
                        .map_err(CompileFailure::into_error)?;
                    Ok(ctx.finish())
                })
            })?;
            optimize_module(&mut module);
            Ok(module)
        }

        fn used_fast_path(source: &str) -> bool {
            with_parser_allocator(|allocator| {
                let options = Options {
                    source_type: SourceType::Script,
                    lang: Lang::Js,
                    preserve_parens: false,
                    comments: CommentMode::None,
                    decode_jsx_html_entities: false,
                };
                let parsed = Parser::init(allocator, source, options, NoTokenParserConfig).parse();
                parsed.diagnostics.is_empty()
                    && parsed
                        .ast
                        .with(|ast| {
                            let total_fn_count = fast_prefilter_script(ast)?;
                            let mut ctx = ModuleCompiler::new_fast(ast, total_fn_count);
                            ctx.compile_program(ast.root_program()).ok()
                        })
                        .is_some()
            })
        }

        fn assert_parity(source: &str, expect_fast: bool) {
            assert_eq!(used_fast_path(source), expect_fast);
            let actual = crate::encode_module(&compile_source(source, "parity.js").unwrap());
            let expected = crate::encode_module(&compile_full_semantic(source).unwrap());
            assert_eq!(actual, expected);
        }

        assert_parity(
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(10);",
            true,
        );

        assert_parity(
            "function counter() { let c = 0; return function () { c += 1; return c; }; }\nconst next = counter();\nnext();",
            true,
        );

        assert_parity(
            "function outer(a) { let b = a + 1; return () => () => a + b; }\nouter(3)()();",
            true,
        );

        assert_parity("const make = (x) => () => x;\nmake(5)();", true);

        assert_parity(
            "function selfRef() { const g = () => g; return g(); }\nselfRef();",
            true,
        );

        assert_parity(
            "function Point(x, y) { this.x = x; this.y = y; }\nPoint.prototype.add = function (o) { return new Point(this.x + o.x, this.y + o.y); };\nnew Point(1, 2).add(new Point(3, 4));",
            true,
        );

        assert_parity(
            "function f(x) { return x + 1; }\nf = (x) => x + 2;\nf(1);",
            false,
        );

        assert_parity("function f(x) { return x + 1; }\nf++;\nf;", false);

        assert_parity(
            "function f(x) { return x + 1; }\nfunction g() { f = (x) => x + 2; }\ng();\nf(1);",
            false,
        );

        assert_parity(
            "function f(x) { return x + 1; }\nfunction g() { let f = 0; f = 2; return f; }\nf(g());",
            true,
        );

        assert_parity(
            "function f(x) { return x + 1; }\n{ let f = 0; f = 2; }\nf(1);",
            true,
        );

        assert_parity("{ let x = 1; const g = () => x + 1; g(); }", false);

        assert_parity(
            "function f() { let g; for (let i = 0; i < 3; i++) { g = () => i; } return g(); }\nf();",
            true,
        );

        assert_parity(
            "function f() { const g = () => x; let x = 1; return g(); }\nf();",
            false,
        );

        assert_parity(
            "function f() { const g = () => x, x = 1; return g(); }\nf();",
            false,
        );

        assert_parity("{ const g = () => x; let x = 1; g(); }", false);

        assert_parity("function f() { let x = x + 1; return x; }\nf();", false);

        assert_parity("function f() { x = 1; let x = 2; return x; }\nf();", false);

        assert_parity(
            "function f() { let a = z; let z = 1; return a; }\nf();",
            false,
        );

        assert_parity("function f() { let a = 1; { let y = y; } }\nf();", false);

        assert_parity("function f() { let a = 1; { a; let a = 2; } }\nf();", false);

        assert_parity(
            "function f() { const a = 1; { const b = a; return b; } }\nf();",
            true,
        );

        assert_parity(
            "function f() { let i = 0; { let j = i; i = j + 1; } return i; }\nf();",
            true,
        );

        assert_parity("function f() { const g = () => g; return g; }\nf();", true);

        assert_parity(
            "function f() { function g() { return 1; } return g(); }\nf();",
            false,
        );

        assert_parity("const f = function named() { return 1; };\nf();", false);

        assert_parity("function f(a = 1) { return a; }\nf();", false);

        assert_parity("const o = { a: 1 };\ndelete o.a;", false);

        assert_parity("'use strict';\nfunction f(x) { return x; }\nf(1);", false);

        assert_parity("const o = { __proto__: null };\no;", false);

        assert_parity(
            include_str!("../../../tasks/benchmark/fixtures/fib.js"),
            true,
        );

        assert_parity(
            include_str!("../../../tasks/benchmark/fixtures/loops.js"),
            true,
        );

        assert_parity(
            include_str!("../../../tasks/benchmark/fixtures/objects.js"),
            true,
        );

        assert_parity(
            include_str!("../../../tasks/benchmark/fixtures/strings.js"),
            true,
        );
    }

    #[test]
    fn fast_analysis_preserves_semantic_syntax_errors() {
        fn is_err(source: &str) -> bool {
            compile_source(source, "err.js").is_err()
        }

        assert!(is_err("let a = 1; let a = 2;"));

        assert!(is_err("function f() {} let f = 1;"));

        assert!(is_err("let f = 1; function f() {}"));

        assert!(is_err("function f(a) { let a = 1; }"));

        assert!(is_err("function f() { let a = 1; let a = 2; }"));

        assert!(is_err("{ let a = 1; let a = 2; }"));

        assert!(is_err("let let = 1;"));

        assert!(is_err("return 1;"));

        assert!(is_err("{ return 1; }"));

        assert!(is_err("break;"));

        assert!(is_err("continue;"));

        assert!(is_err(
            "for (let i = 0; i < 1; i++) { const f = () => { break; }; }"
        ));

        assert!(is_err(
            "function outer() { for (let i = 0; i < 1; i++) { const f = () => { break; }; } }"
        ));

        assert!(is_err(
            "for (let i = 0; i < 1; i++) { const f = function () { continue; }; }"
        ));

        assert!(is_err("const o = { __proto__: 1, __proto__: 2 };"));

        assert!(is_err("const o = { '\\u005f_proto__': 1, __proto__: 2 };"));

        assert!(is_err("'use strict'; var eval = 1;"));

        assert!(is_err("function f() { 'use strict'; return 012; }"));

        assert!(is_err("const re = /[/;"));

        assert!(is_err("function f() { return super.x; }"));

        assert!(is_err("const f = (a, a) => a;"));
    }

    #[test]
    fn direct_eval_context() {
        fn eval_ctx(source: &str) -> DirectEvalContext {
            let module = compile_source(source, "eval.js").unwrap();
            let ctx = module
                .functions
                .iter()
                .flat_map(|f| &f.code)
                .find_map(|i| match *i {
                    Instr::DirectEval { ctx, .. } => Some(ctx),
                    _ => None,
                })
                .expect(source);
            DirectEvalContext::decode(&module.strings[ctx as usize])
        }
        fn names(ctx: &DirectEvalContext) -> Vec<&str> {
            ctx.lexical_names.iter().map(String::as_str).collect()
        }

        let ctx = eval_ctx("eval('1');");
        assert!(!ctx.strict && !ctx.in_class_field_initializer);
        assert!(ctx.lexical_names.is_empty());

        let ctx = eval_ctx("'use strict'; let x; eval('1');");
        assert!(ctx.strict);
        assert!(ctx.lexical_names.is_empty());

        let ctx = eval_ctx("let g; function f(a) { var v; let x; { const y = 1; eval('1'); } }");
        assert_eq!(names(&ctx), ["x", "y"]);

        let ctx = eval_ctx("try { g(); } catch (e) { let x; eval('1'); }");
        assert_eq!(names(&ctx), ["x"]);

        let ctx = eval_ctx("function f(a, b = eval('1')) { let x; }");
        assert_eq!(names(&ctx), ["a", "arguments", "b"]);

        let ctx = eval_ctx("const f = (a, b = eval('1')) => { let x; };");
        assert_eq!(names(&ctx), ["a", "b"]);

        let ctx = eval_ctx("function f(a = 1) { let x; eval('1'); }");
        assert_eq!(names(&ctx), ["x"]);

        let ctx = eval_ctx("class C { x = () => eval('1'); }");
        assert!(ctx.strict && ctx.in_class_field_initializer);

        let ctx = eval_ctx("class C { static x = eval('1'); }");
        assert!(ctx.in_class_field_initializer);

        let ctx = eval_ctx("class C { x = function () { return eval('1'); }; }");
        assert!(!ctx.in_class_field_initializer);
    }

    #[test]
    fn direct_eval_bindings() {
        fn eval_ctx(source: &str) -> DirectEvalContext {
            let module = compile_source(source, "eval.js").unwrap();
            let ctx = module
                .functions
                .iter()
                .flat_map(|f| &f.code)
                .find_map(|i| match *i {
                    Instr::DirectEval { ctx, .. } => Some(ctx),
                    _ => None,
                })
                .expect(source);
            DirectEvalContext::decode(&module.strings[ctx as usize])
        }
        // The names and the `own` flags of the bindings, without variable objects.
        fn bindings(ctx: &DirectEvalContext) -> Vec<(&str, bool)> {
            let named = ctx.bindings.iter();
            let named = named.filter(|b| b.kind != EvalBindingKind::VarObject);
            named.map(|b| (b.name.as_str(), b.own)).collect()
        }

        let ctx = eval_ctx("eval('1');");
        assert!(ctx.bindings.is_empty());

        let ctx = eval_ctx("function f(a) { var v; eval('1'); }");
        assert_eq!(
            bindings(&ctx),
            [("arguments", true), ("a", true), ("v", true)]
        );
        assert!(ctx.function_var_env);

        let ctx = eval_ctx("function f(a) { 'use strict'; eval('1'); }");
        assert_eq!(bindings(&ctx), [("arguments", true), ("a", true)]);
        assert!(!ctx.function_var_env);

        let ctx = eval_ctx("function f(a) { return () => eval('1'); }");
        assert_eq!(bindings(&ctx), [("arguments", false), ("a", false)]);

        let ctx = eval_ctx("function f(a = 1, g = () => a) { var v; eval('1'); }");
        assert_eq!(
            bindings(&ctx),
            [
                ("arguments", false),
                ("a", false),
                ("g", false),
                ("v", true)
            ]
        );

        let ctx = eval_ctx("function f() { let l; { const c = 1; eval('1'); } }");
        assert_eq!(
            bindings(&ctx),
            [("arguments", true), ("l", true), ("c", false)]
        );
    }

    #[test]
    fn direct_eval_early_errors() {
        fn is_err(source: &str, ctx: &DirectEvalContext) -> bool {
            compile_direct_eval_source(source, "eval.js", ctx).is_err()
        }
        fn lexical(names: &[&str]) -> DirectEvalContext {
            DirectEvalContext {
                lexical_names: names.iter().map(|n| (*n).to_owned()).collect(),
                ..DirectEvalContext::default()
            }
        }
        let strict = DirectEvalContext {
            strict: true,
            ..DirectEvalContext::default()
        };
        let field = DirectEvalContext {
            in_class_field_initializer: true,
            ..DirectEvalContext::default()
        };

        assert!(is_err("var x;", &lexical(&["x"])));

        assert!(is_err("{ for (var x of []); }", &lexical(&["x"])));

        assert!(is_err("function x() {}", &lexical(&["x"])));

        assert!(!is_err("{ function x() {} }", &lexical(&["x"])));

        assert!(!is_err("let x;", &lexical(&["x"])));

        assert!(!is_err("var y;", &lexical(&["x"])));

        assert!(!is_err("'use strict'; var x;", &lexical(&["x"])));

        assert!(is_err("var public;", &strict));

        assert!(!is_err("var public;", &DirectEvalContext::default()));

        assert!(!is_err("#!", &strict));

        assert!(!is_err("#!x\nvar y;", &strict));

        assert!(is_err("#!x\nvar public;", &strict));

        assert!(is_err("arguments;", &field));

        assert!(is_err("() => arguments;", &field));

        assert!(!is_err("(function () { return arguments; });", &field));
    }

    #[test]
    fn tls_allocator_recovers_after_errors_large_scripts_and_concurrency() {
        fn large_script(stmts: usize) -> String {
            let mut src = String::with_capacity(stmts * 32);
            src.push_str("function run() {\nlet s = 0;\n");
            for i in 0..stmts {
                src.push_str(&format!("s = s + {i};\n"));
            }
            src.push_str("return s;\n}\nrun();");
            src
        }

        for _ in 0..8 {
            assert!(compile_source("let a = 1; let a = 2;", "dup.js").is_err());
            assert!(compile_source("function ( {", "parse.js").is_err());
            let ok = compile_source("function add(a, b) { return a + b; }\nadd(1, 2);", "ok.js")
                .unwrap();
            assert_eq!(ok.functions.len(), 2);
        }

        let big = compile_source(&large_script(12_000), "large.js").unwrap();
        assert_eq!(big.functions.len(), 2);
        let retained = PARSER_ALLOC.with(|cell| cell.borrow().allocated_bytes());
        assert!(retained <= MAX_RETAINED_ALLOCATOR_BYTES);

        let nested = with_parser_allocator(|_| {
            compile_source(
                "function outer(x) { return () => x + 1; }\nouter(41)();",
                "reentrant.js",
            )
            .unwrap()
        });
        assert_eq!(nested.functions.len(), 3);
        assert_eq!(nested.functions[1].num_local_cells, 1);

        let handles: Vec<_> = (0..4)
            .map(|t| {
                std::thread::spawn(move || {
                    for i in 0..10 {
                        let src = format!(
                            "function f(n) {{ let s = {i}; return () => s + n + {t}; }}\nf(1)();"
                        );
                        let m = compile_source(&src, "thread.js").unwrap();
                        assert_eq!(m.functions.len(), 3);
                        assert_eq!(m.functions[1].num_local_cells, 2);
                        assert_eq!(m.functions[2].upvalues.len(), 2);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn redundant_moves_eliminated() {
        fn fn_moves(src: &str) -> usize {
            let m = compile_source(src, "moves.js").unwrap();
            m.functions[1]
                .code
                .iter()
                .filter(|i| matches!(i, Instr::Move { .. }))
                .count()
        }

        assert_eq!(
            fn_moves(
                "function f(n) { let s = 0; for (let i = 0; i < n; i++) { s += i; } return s; }"
            ),
            0
        );

        assert_eq!(fn_moves("function f(x, y) { this.x = x; this.y = y; }"), 0);

        assert_eq!(
            fn_moves(
                "function f(a, b, arr, i) { a = a + b; b = -a; arr[i] = b; arr.push(a); return { a, b }; }"
            ),
            0
        );

        assert_eq!(
            fn_moves("function f(x) { if (x < 2) return x; return f(x - 1); }"),
            0
        );

        assert_eq!(fn_moves("function f(g, x) { x = g(x); return x; }"), 0);

        assert!(fn_moves("function f(x) { try { return x; } finally { x = 2; } }") >= 1);
    }

    #[test]
    fn direct_fused_emission_and_body_trimming() {
        fn fn_proto(src: &str) -> FunctionProto {
            compile_source(src, "direct_fuse.js").unwrap().functions[1].clone()
        }

        let add_imm = fn_proto("function f(x) { return x + 32767; }");
        assert!(
            add_imm
                .code
                .iter()
                .any(|i| matches!(i, Instr::AddIntImm { imm: 32767, .. }))
        );
        assert!(
            !add_imm
                .code
                .iter()
                .any(|i| matches!(i, Instr::LoadUndef { .. }))
        );

        let sub_neg = fn_proto("function f(x) { x -= -32768; return x; }");
        assert!(
            sub_neg
                .code
                .iter()
                .any(|i| matches!(i, Instr::SubIntImm { imm: -32768, .. }))
        );

        let neg_zero = fn_proto("function f(x) { return x + -0.0; }");
        assert!(
            !neg_zero
                .code
                .iter()
                .any(|i| matches!(i, Instr::AddIntImm { .. }))
        );

        let out_of_i16 = fn_proto("function f(x) { return x + 32768; }");
        assert!(
            !out_of_i16
                .code
                .iter()
                .any(|i| matches!(i, Instr::AddIntImm { .. }))
        );

        let side_effect_cmp = fn_proto("function f(a) { if (a < (a = 2)) return 1; return 0; }");
        assert!(
            side_effect_cmp
                .code
                .iter()
                .any(|i| matches!(i, Instr::Move { .. }))
        );
        assert!(
            side_effect_cmp
                .code
                .iter()
                .any(|i| matches!(i, Instr::LtJumpFalse { .. }))
        );

        let throw_tail = fn_proto("function f(x) { throw x; }");
        assert_eq!(throw_tail.code, vec![Instr::Throw { val: 0 }]);

        let using_tail = fn_proto("function f(r) { using x = r; return x; }");
        assert!(
            using_tail
                .code
                .iter()
                .any(|i| matches!(i, Instr::Dispose { .. }))
        );

        let coerce_try = fn_proto("function f() { try { return this; } catch (e) { return e; } }");
        assert_eq!(coerce_try.code.first(), Some(&Instr::CoerceThis));
        assert!(coerce_try.handlers.iter().all(|h| h.try_start >= 1));

        let coerce_gen = fn_proto("function* g() { try { yield this; } finally { this.x = 1; } }");
        assert_eq!(coerce_gen.code.first(), Some(&Instr::CoerceThis));
        assert!(coerce_gen.return_handlers.iter().all(|h| h.try_start >= 1));
    }
}
