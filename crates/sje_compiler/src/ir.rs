//! Register-based bytecode IR shared by the SJE VM and Cranelift AOT backend.

/// Compile-time constant value stored in a module's constant pool.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstValue {
    Int(i32),
    Float(f64),
    Str(u32),
    Bool(bool),
    Null,
    Undefined,
    /// Decimal string index in `CompiledModule::strings` representing a `BigInt`.
    BigInt(u32),
}

/// Describes how a closure captures one upvalue from its enclosing function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpvalueDesc {
    /// If `true`, `index` is a local cell slot in the immediately enclosing frame.
    /// If `false`, `index` is an upvalue index in the enclosing closure.
    pub is_local: bool,
    pub index: u16,
}

/// Try/catch exception handler table entry for a function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExceptionHandler {
    /// Inclusive start PC of the protected region.
    pub try_start: u32,
    /// Exclusive end PC of the protected region.
    pub try_end: u32,
    /// Target PC of the catch handler.
    pub catch_pc: u32,
    /// Register receiving the thrown value in the catch handler.
    pub catch_reg: u16,
}

/// Generator `.return()` cleanup handler table entry for `try...finally` and active `for...of`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReturnHandler {
    /// Inclusive start PC of the protected region.
    pub try_start: u32,
    /// Exclusive end PC of the protected region.
    pub try_end: u32,
    /// Target PC of the return cleanup handler.
    pub handler_pc: u32,
    /// Register receiving the `.return(val)` completion value.
    pub ret_reg: u16,
}

/// Register-based bytecode instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instr {
    // Loads & moves
    LoadConst {
        dst: u16,
        idx: u32,
    },
    LoadInt {
        dst: u16,
        imm: i32,
    },
    LoadUndef {
        dst: u16,
    },
    LoadNull {
        dst: u16,
    },
    LoadTrue {
        dst: u16,
    },
    LoadFalse {
        dst: u16,
    },
    LoadThis {
        dst: u16,
    },
    Move {
        dst: u16,
        src: u16,
    },

    // Globals & upvalues
    GetGlobal {
        dst: u16,
        name: u32,
    },
    GetGlobalOrUndef {
        dst: u16,
        name: u32,
    },
    SetGlobal {
        name: u32,
        src: u16,
    },
    GetUpval {
        dst: u16,
        idx: u16,
    },
    SetUpval {
        idx: u16,
        src: u16,
    },
    GetLocalCell {
        dst: u16,
        slot: u16,
    },
    SetLocalCell {
        slot: u16,
        src: u16,
    },
    ReboxLocalCell {
        slot: u16,
    },
    LoadNewTarget {
        dst: u16,
    },
    LoadArguments {
        dst: u16,
    },

    // Arithmetic & bitwise
    Add {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    AddIntImm {
        dst: u16,
        lhs: u16,
        imm: i16,
    },
    Sub {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    SubIntImm {
        dst: u16,
        lhs: u16,
        imm: i16,
    },
    Mul {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Div {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Rem {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Pow {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Neg {
        dst: u16,
        src: u16,
    },
    BitNot {
        dst: u16,
        src: u16,
    },
    BitAnd {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    BitOr {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    BitXor {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Shl {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Shr {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Ushr {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Inc {
        reg: u16,
    },
    Dec {
        reg: u16,
    },
    ToNumber {
        dst: u16,
        src: u16,
    },
    ToString {
        dst: u16,
        src: u16,
    },
    Not {
        dst: u16,
        src: u16,
    },
    TypeOf {
        dst: u16,
        src: u16,
    },

    // Comparisons
    StrictEq {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    StrictNe {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Eq {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Ne {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Lt {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Le {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Gt {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    Ge {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    In {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },
    InstanceOf {
        dst: u16,
        lhs: u16,
        rhs: u16,
    },

    // Control flow & fused branches
    Jump {
        target: u32,
    },
    JumpIfFalse {
        cond: u16,
        target: u32,
    },
    JumpIfTrue {
        cond: u16,
        target: u32,
    },
    JumpIfNullish {
        val: u16,
        target: u32,
    },
    JumpIfNotNullish {
        val: u16,
        target: u32,
    },
    LtJumpFalse {
        lhs: u16,
        rhs: u16,
        target: u32,
    },
    LeJumpFalse {
        lhs: u16,
        rhs: u16,
        target: u32,
    },
    LtIntImmJumpFalse {
        lhs: u16,
        imm: i16,
        target: u32,
    },

    // Objects, arrays & properties
    NewObject {
        dst: u16,
        cap: u16,
    },
    NewArray {
        dst: u16,
        start: u16,
        count: u16,
    },
    ArrayPush {
        arr: u16,
        val: u16,
    },
    ArraySpread {
        arr: u16,
        src: u16,
    },
    ObjectSpread {
        obj: u16,
        src: u16,
    },
    GetProp {
        dst: u16,
        obj: u16,
        key: u32,
        ic: u32,
    },
    SetProp {
        obj: u16,
        key: u32,
        val: u16,
        ic: u32,
    },
    GetElem {
        dst: u16,
        obj: u16,
        key: u16,
    },
    SetElem {
        obj: u16,
        key: u16,
        val: u16,
    },
    DefineOwnProp {
        obj: u16,
        key: u32,
        val: u16,
    },
    DefineDataProp {
        obj: u16,
        key: u16,
        val: u16,
    },
    ToPropKey {
        dst: u16,
        src: u16,
    },
    DeleteElem {
        dst: u16,
        obj: u16,
        key: u16,
    },
    ObjectKeys {
        dst: u16,
        obj: u16,
    },
    SetProto {
        obj: u16,
        proto: u16,
    },
    DefineAccessor {
        obj: u16,
        key: u16,
        func: u16,
        is_setter: bool,
    },
    FreezeObject {
        obj: u16,
    },
    GetTemplateObject {
        dst: u16,
        site_id: u32,
    },
    SetHomeObject {
        func: u16,
        home: u16,
    },
    SetSuperCtor {
        func: u16,
        super_ctor: u16,
    },
    SetFieldInit {
        func: u16,
        init_fn: u16,
    },
    SuperCall {
        dst: u16,
        args_start: u16,
        argc: u16,
    },
    GetSuperProp {
        dst: u16,
        key: u32,
    },
    GetSuperElem {
        dst: u16,
        key: u16,
    },
    AllocPrivateBrand {
        dst: u16,
    },
    DefinePrivate {
        obj: u16,
        brand: u16,
        slot_id: u32,
        val: u16,
        kind: u8,
    },
    GetPrivate {
        dst: u16,
        obj: u16,
        brand: u16,
        slot_id: u32,
    },
    SetPrivate {
        obj: u16,
        brand: u16,
        slot_id: u32,
        val: u16,
    },
    HasPrivate {
        dst: u16,
        obj: u16,
        brand: u16,
        slot_id: u32,
    },
    PushWith {
        obj: u16,
    },
    PopWith,
    GetWithVar {
        dst: u16,
        name: u32,
        limit: u16,
        has_lexical: bool,
    },
    SetWithVar {
        handled: u16,
        name: u32,
        src: u16,
        limit: u16,
    },
    Dispose {
        reg: u16,
        is_async: bool,
    },
    MakeSuppressedError {
        dst: u16,
        error: u16,
        suppressed: u16,
    },
    ThrowTypeError {
        msg: u32,
    },

    // Closures, calls & exceptions
    MakeClosure {
        dst: u16,
        proto_id: u32,
    },
    Call {
        dst: u16,
        callee: u16,
        args_start: u16,
        argc: u16,
    },
    CallWithThis {
        dst: u16,
        callee: u16,
        this_reg: u16,
        args_start: u16,
        argc: u16,
    },
    CallMethod {
        dst: u16,
        obj: u16,
        key: u32,
        args_start: u16,
        argc: u16,
        ic: u32,
    },
    CallKnown {
        dst: u16,
        proto_id: u32,
        args_start: u16,
        argc: u16,
    },
    CallSpread {
        dst: u16,
        callee: u16,
        this_reg: u16,
        args_arr: u16,
    },
    Construct {
        dst: u16,
        callee: u16,
        args_start: u16,
        argc: u16,
    },
    Return {
        val: u16,
    },
    Throw {
        val: u16,
    },
    // Iteration, generators & async/await
    GetIterator {
        dst: u16,
        src: u16,
        is_async: bool,
    },
    IterStep {
        dst_val: u16,
        dst_done: u16,
        iter: u16,
    },
    IterClose {
        iter: u16,
    },
    Yield {
        dst: u16,
        val: u16,
    },
    Await {
        dst: u16,
        val: u16,
    },
    NewRegExp {
        dst: u16,
        pattern: u32,
        flags: u32,
    },
    // ES Modules
    ImportModule {
        dst: u16,
        spec: u32,
        is_json: bool,
    },
    DynamicImport {
        dst: u16,
        spec: u16,
        opts: u16,
    },
    LoadImportMeta {
        dst: u16,
    },
    ExportBinding {
        name: u32,
        val: u16,
    },
    ReexportBinding {
        name: u32,
        ns: u16,
        src_name: u32,
    },
    ExportStar {
        ns: u16,
    },
    Nop,
}

/// Compiled prototype for a single JavaScript function (or top-level script).
#[derive(Clone, Debug)]
pub struct FunctionProto {
    /// Index into `CompiledModule::strings`.
    pub name_str: u32,
    /// Declared parameter count (excluding rest parameter).
    pub arity: u16,
    /// Whether the function has a `...rest` parameter at register `arity`.
    pub has_rest: bool,
    /// Whether this function is an arrow function (lexical `this`).
    pub is_arrow: bool,
    /// Whether this function is a generator (`function*`).
    pub is_generator: bool,
    /// Whether this function is async (`async function` / `async () =>`).
    pub is_async: bool,
    /// Whether this function references the `arguments` object.
    pub uses_arguments: bool,
    /// Total registers in this function's frame.
    pub num_regs: u16,
    /// Number of heap upvalue cells allocated when entering this function.
    pub num_local_cells: u16,
    /// Parameter indices (`param_idx -> cell_slot`) that must be copied into
    /// local upvalue cells upon function entry.
    pub captured_params: Vec<(u16, u16)>,
    /// Upvalues captured from enclosing scopes.
    pub upvalues: Vec<UpvalueDesc>,
    /// Number of inline cache slots referenced by instructions in `code`.
    pub ic_count: u32,
    /// Exception handler table for `try`/`catch`.
    pub handlers: Vec<ExceptionHandler>,
    /// Return cleanup handler table for generator `.return()` unwinding.
    pub return_handlers: Vec<ReturnHandler>,
    /// Flat instruction stream.
    pub code: Vec<Instr>,
}

/// Static ES module dependency specifier (`import`, `export ... from`, `export * from`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleDep {
    /// Specifier string index into `CompiledModule::strings`.
    pub spec: u32,
    /// Whether this import carries `with { type: "json" }`.
    pub is_json: bool,
}

/// Complete ahead-of-time compiled module ready for VM execution, Cranelift AOT
/// codegen, or `.sjec` serialization.
#[derive(Clone, Debug)]
pub struct CompiledModule {
    /// Interned string table referenced by string indices in constants and instructions.
    pub strings: Vec<String>,
    /// Constant pool referenced by `LoadConst`.
    pub constants: Vec<ConstValue>,
    /// Function prototypes (`functions[0]` is always the top-level entry).
    pub functions: Vec<FunctionProto>,
    /// Tagged template literal sites (`(cooked_str_ids, raw_str_ids)`).
    pub template_sites: Vec<(Vec<u32>, Vec<u32>)>,
    /// Static ES module dependencies in source order (empty for scripts).
    pub module_deps: Vec<ModuleDep>,
}
