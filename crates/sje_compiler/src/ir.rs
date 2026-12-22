//! Register-based bytecode IR shared by the SJE VM and Cranelift AOT backend.

/// Compile-time constant value stored in a module's constant pool.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstValue {
    Int(i32),
    Float(f64),
    Str(u32),
    /// String pool index of a literal with lone surrogates, stored as four
    /// hexadecimal digits per UTF-16 code unit in the UTF-8 pool.
    Utf16(u32),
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

/// `SetFunctionName` prefix: none.
pub const FN_NAME_PREFIX_NONE: u16 = 0;
/// `SetFunctionName` prefix: `"get "`.
pub const FN_NAME_PREFIX_GET: u16 = 1;
/// `SetFunctionName` prefix: `"set "`.
pub const FN_NAME_PREFIX_SET: u16 = 2;

/// `DefineMethod` kind: a method, defined as a data property.
pub const METHOD_KIND_METHOD: u16 = 0;
/// `DefineMethod` kind: a getter.
pub const METHOD_KIND_GET: u16 = 1;
/// `DefineMethod` kind: a setter.
pub const METHOD_KIND_SET: u16 = 2;

/// `NewDecoratorContext` kind: a class decorator.
pub const DECORATOR_KIND_CLASS: u16 = 0;
/// `NewDecoratorContext` kind: a method decorator.
pub const DECORATOR_KIND_METHOD: u16 = 1;
/// `NewDecoratorContext` kind: a getter decorator.
pub const DECORATOR_KIND_GETTER: u16 = 2;
/// `NewDecoratorContext` kind: a setter decorator.
pub const DECORATOR_KIND_SETTER: u16 = 3;
/// `NewDecoratorContext` kind: a field decorator.
pub const DECORATOR_KIND_FIELD: u16 = 4;
/// `NewDecoratorContext` kind: an `accessor` field decorator.
pub const DECORATOR_KIND_ACCESSOR: u16 = 5;
/// `NewDecoratorContext` flag: the decorated element is static. It combines with the kind
/// by bitwise or.
pub const DECORATOR_FLAG_STATIC: u16 = 0x100;

/// Register-based bytecode instruction.
///
/// Discriminants match `.sjec` wire opcodes (`0..=121`, `180..=181`, `190..=195`, and `200`)
/// and the `#[repr(C, u8)]` layout enables direct tag reads and shape-driven `.sjec`
/// serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, u8)]
pub enum Instr {
    // Loads & moves
    LoadConst {
        dst: u16,
        idx: u32,
    } = 0,
    LoadInt {
        dst: u16,
        imm: i32,
    } = 1,
    LoadUndef {
        dst: u16,
    } = 2,
    LoadNull {
        dst: u16,
    } = 3,
    LoadTrue {
        dst: u16,
    } = 4,
    LoadFalse {
        dst: u16,
    } = 5,
    LoadThis {
        dst: u16,
    } = 6,
    /// Replaces the `this` value of the current call by the result of ECMA-262
    /// OrdinaryCallBindThis for a non-strict function: `undefined` and `null` become the
    /// global object. The compiler emits it as the first instruction of a non-strict,
    /// non-arrow function that reads `this`.
    CoerceThis = 120,
    Move {
        dst: u16,
        src: u16,
    } = 7,

    // Globals & upvalues
    GetGlobal {
        dst: u16,
        name: u32,
    } = 8,
    GetGlobalOrUndef {
        dst: u16,
        name: u32,
    } = 76,
    SetGlobal {
        name: u32,
        src: u16,
    } = 9,
    /// ECMA-262 GlobalDeclarationInstantiation (or EvalDeclarationInstantiation for eval
    /// code whose variable environment is the global environment). `decls` is an index into
    /// `CompiledModule::strings` holding the declarations of the code, encoded by
    /// [`GlobalDeclarations::encode`].
    ///
    /// Throws a `SyntaxError` or a `TypeError` when a declaration conflicts with an existing
    /// global binding, and otherwise creates the bindings before the code runs.
    DeclareGlobals {
        decls: u32,
    } = 180,
    /// `delete name` for an identifier that resolves to the global environment: deletes the
    /// own property `name` of the global object and writes the result to `dst`.
    DeleteGlobal {
        dst: u16,
        name: u32,
    } = 181,
    /// Evaluates the declaration of the global lexical binding `name` (`let`, `const`, or
    /// `class` in a script): stores `src` in the binding and so ends its temporal dead zone.
    /// An assignment to the binding uses `SetGlobal`, which throws a `ReferenceError` while
    /// the binding is uninitialized.
    InitGlobal {
        name: u32,
        src: u16,
    } = 182,
    GetUpval {
        dst: u16,
        idx: u16,
    } = 10,
    SetUpval {
        idx: u16,
        src: u16,
    } = 11,
    GetLocalCell {
        dst: u16,
        slot: u16,
    } = 12,
    SetLocalCell {
        slot: u16,
        src: u16,
    } = 13,
    ReboxLocalCell {
        slot: u16,
    } = 77,
    /// Stores the uninitialized sentinel in `dst`, so that a later `CheckTdz` on a
    /// `let`, `const`, or `class` binding before its declaration runs throws.
    LoadEmpty {
        dst: u16,
    } = 190,
    /// Throws a `ReferenceError` for the binding named by string `name` if `src` holds
    /// the uninitialized sentinel (the binding is in its temporal dead zone).
    CheckTdz {
        src: u16,
        name: u32,
    } = 191,
    LoadNewTarget {
        dst: u16,
    } = 78,
    LoadArguments {
        dst: u16,
    } = 79,

    // Arithmetic & bitwise
    Add {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 14,
    AddIntImm {
        dst: u16,
        lhs: u16,
        imm: i16,
    } = 15,
    Sub {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 16,
    SubIntImm {
        dst: u16,
        lhs: u16,
        imm: i16,
    } = 17,
    Mul {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 18,
    Div {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 19,
    Rem {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 20,
    Pow {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 21,
    Neg {
        dst: u16,
        src: u16,
    } = 22,
    BitNot {
        dst: u16,
        src: u16,
    } = 23,
    BitAnd {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 24,
    BitOr {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 25,
    BitXor {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 26,
    Shl {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 27,
    Shr {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 28,
    Ushr {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 29,
    Inc {
        reg: u16,
    } = 30,
    Dec {
        reg: u16,
    } = 31,
    ToNumber {
        dst: u16,
        src: u16,
    } = 32,
    ToString {
        dst: u16,
        src: u16,
    } = 75,
    Not {
        dst: u16,
        src: u16,
    } = 33,
    TypeOf {
        dst: u16,
        src: u16,
    } = 34,

    // Comparisons
    StrictEq {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 35,
    StrictNe {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 36,
    Eq {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 37,
    Ne {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 38,
    Lt {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 39,
    Le {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 40,
    Gt {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 41,
    Ge {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 42,
    In {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 43,
    InstanceOf {
        dst: u16,
        lhs: u16,
        rhs: u16,
    } = 44,

    // Control flow & fused branches
    Jump {
        target: u32,
    } = 45,
    JumpIfFalse {
        cond: u16,
        target: u32,
    } = 46,
    JumpIfTrue {
        cond: u16,
        target: u32,
    } = 47,
    JumpIfNullish {
        val: u16,
        target: u32,
    } = 48,
    JumpIfNotNullish {
        val: u16,
        target: u32,
    } = 49,
    LtJumpFalse {
        lhs: u16,
        rhs: u16,
        target: u32,
    } = 50,
    LeJumpFalse {
        lhs: u16,
        rhs: u16,
        target: u32,
    } = 51,
    LtIntImmJumpFalse {
        lhs: u16,
        imm: i16,
        target: u32,
    } = 52,

    // Objects, arrays & properties
    NewObject {
        dst: u16,
        cap: u16,
    } = 53,
    NewArray {
        dst: u16,
        start: u16,
        count: u16,
    } = 54,
    ArrayPush {
        arr: u16,
        val: u16,
    } = 55,
    ArraySpread {
        arr: u16,
        src: u16,
    } = 56,
    ObjectSpread {
        obj: u16,
        src: u16,
    } = 57,
    /// Creates the rest object of an object destructuring pattern in `dst`: a new ordinary
    /// object with ECMA-262 `CopyDataProperties(dst, src, excluded)`, where `excluded` holds
    /// an array of the property keys that the pattern already read.
    ObjectRest {
        dst: u16,
        src: u16,
        excluded: u16,
    } = 118,
    GetProp {
        dst: u16,
        obj: u16,
        key: u32,
        ic: u32,
    } = 58,
    SetProp {
        obj: u16,
        key: u32,
        val: u16,
        ic: u32,
    } = 59,
    GetElem {
        dst: u16,
        obj: u16,
        key: u16,
    } = 60,
    SetElem {
        obj: u16,
        key: u16,
        val: u16,
    } = 61,
    DefineOwnProp {
        obj: u16,
        key: u32,
        val: u16,
    } = 110,
    DefineDataProp {
        obj: u16,
        key: u16,
        val: u16,
    } = 111,
    ToPropKey {
        dst: u16,
        src: u16,
    } = 112,
    /// Replaces the computed member key in `key` with `ToPrimitive(key, string)`
    /// (the step of `ToPropertyKey` that runs user code) when the key is an object
    /// and the base in `obj` is not `null` or `undefined`. Other keys stay
    /// unchanged. A compound assignment or an update expression emits it so that
    /// the read and the write of the reference convert the key once.
    ToElemKey {
        obj: u16,
        key: u16,
    } = 200,
    DeleteElem {
        dst: u16,
        obj: u16,
        key: u16,
    } = 62,
    ObjectKeys {
        dst: u16,
        obj: u16,
    } = 63,
    /// Sets `state` to a falsy value when the `for-in` statement over `obj` must skip
    /// `key`, the key at index `idx` of the array from [`Instr::ObjectKeys`], because
    /// its property was deleted before the loop reached it, and to a truthy value
    /// otherwise. The loop keeps no other value in `state`. At the first key (`idx` is
    /// `0`), the instruction ignores `state` and takes the state that the loop's
    /// `ObjectKeys` chose.
    ForInHas {
        state: u16,
        obj: u16,
        key: u16,
        idx: u16,
    } = 230,
    /// Sets the `[[Prototype]]` of the ordinary object `obj` to `proto` when `proto` is an
    /// object or `null`. Does nothing for other values.
    SetProto {
        obj: u16,
        proto: u16,
    } = 64,
    DefineAccessor {
        obj: u16,
        key: u16,
        func: u16,
        is_setter: bool,
    } = 74,
    FreezeObject {
        obj: u16,
    } = 80,
    GetTemplateObject {
        dst: u16,
        site_id: u32,
    } = 114,
    SetHomeObject {
        func: u16,
        home: u16,
    } = 81,
    SetSuperCtor {
        func: u16,
        super_ctor: u16,
    } = 82,
    SetFieldInit {
        func: u16,
        init_fn: u16,
    } = 83,
    /// ECMA-262 `SetFunctionName(func, key, prefix)` for a function or class named by a
    /// runtime property key, where `prefix` is one of the `FN_NAME_PREFIX_*` constants.
    ///
    /// Does nothing when `func` is not a closure or when its `name` was already redefined.
    SetFunctionName {
        func: u16,
        key: u16,
        prefix: u16,
    } = 116,
    /// Defines the class element `func` on `obj` under the property key `key`, where `kind`
    /// is one of the `METHOD_KIND_*` constants (ECMA-262 `DefineMethodProperty` and the
    /// accessor cases of `MethodDefinitionEvaluation`).
    ///
    /// The property is not enumerable and is configurable; a method is also writable.
    /// Throws a `TypeError` when the property cannot be defined.
    DefineMethod {
        obj: u16,
        key: u16,
        func: u16,
        kind: u16,
    } = 117,
    SuperCall {
        dst: u16,
        args_start: u16,
        argc: u16,
    } = 84,
    /// `super(...)` in the derived class constructor `regs[func]`, or in an arrow function
    /// nested in it, where the constructor call has the `new.target` value `regs[func + 1]`
    /// (ECMA-262 SuperCall). `dst` = the new `this` value. The compiler emits it for a
    /// constructor that keeps its `this` value in local cell 0 for its arrow functions.
    ///
    /// Binds `this` in local cell 0 of that constructor call, which an arrow function
    /// captures as its upvalue 0, and in the frame of the call while it is running, before the
    /// field initializers run. Throws a `ReferenceError` when `this` is already bound.
    /// `argc == u16::MAX` means that `regs[args_start]` is an array of the arguments, as in
    /// `SuperCall`.
    SuperCallFrom {
        dst: u16,
        func: u16,
        args_start: u16,
        argc: u16,
    } = 220,
    GetSuperProp {
        dst: u16,
        key: u32,
    } = 85,
    GetSuperElem {
        dst: u16,
        key: u16,
    } = 86,
    AllocPrivateBrand {
        dst: u16,
    } = 113,
    DefinePrivate {
        obj: u16,
        brand: u16,
        slot_id: u32,
        val: u16,
        kind: u8,
    } = 87,
    GetPrivate {
        dst: u16,
        obj: u16,
        brand: u16,
        slot_id: u32,
    } = 88,
    SetPrivate {
        obj: u16,
        brand: u16,
        slot_id: u32,
        val: u16,
    } = 89,
    HasPrivate {
        dst: u16,
        obj: u16,
        brand: u16,
        slot_id: u32,
    } = 90,
    /// Replaces the value in `obj` with `ToObject(value)`, the binding object of the object
    /// environment that a `with` statement creates (ECMA-262 14.11.2 step 2).
    EnterWith {
        obj: u16,
    } = 91,
    /// Writes `GetBindingValue(name, S)` of the object environment with the binding object in
    /// `obj` to `dst` (ECMA-262 9.1.1.2.6), where `S` is the strictness of the function.
    GetWithBinding {
        dst: u16,
        obj: u16,
        name: u32,
    } = 92,
    /// Performs `SetMutableBinding(name, src, S)` of the object environment with the binding
    /// object in `obj` (ECMA-262 9.1.1.2.5), where `S` is the strictness of the function.
    SetWithBinding {
        obj: u16,
        name: u32,
        src: u16,
    } = 93,
    /// Writes to `dst` the first of the `count` binding objects in the registers from `objs`
    /// whose object environment has a binding for `name` (ECMA-262 9.1.1.2.1 `HasBinding`
    /// with `withEnvironment` true), or `undefined` if none has one.
    ResolveWith {
        dst: u16,
        name: u32,
        objs: u16,
        count: u16,
    } = 94,
    /// `dst` = the record of the resource of a `using` (or `await using`) declaration whose
    /// value is `src`: checks the value, reads its dispose method once
    /// (ECMA-262 `AddDisposableResource`), and throws a `TypeError` when the value is not
    /// disposable. `dst` is `undefined` for a `null` or `undefined` value.
    AddDisposable {
        dst: u16,
        src: u16,
        is_async: bool,
    } = 122,
    /// Disposes the resource of the record in `reg`. It calls the dispose method that
    /// `AddDisposable` read. When `is_async` is true, it also awaits the result like `Await`,
    /// which writes the result to `reg`.
    Dispose {
        reg: u16,
        is_async: bool,
    } = 95,
    MakeSuppressedError {
        dst: u16,
        error: u16,
        suppressed: u16,
    } = 115,
    ThrowTypeError {
        msg: u32,
    } = 96,
    /// Writes to `dst` the context object that a decorator receives (TC39 decorators):
    /// `kind` is a `DECORATOR_KIND_*` constant, optionally combined with
    /// `DECORATOR_FLAG_STATIC`. `name` holds the class name or the property key of the
    /// element, and `inits` an array that `context.addInitializer` appends to.
    NewDecoratorContext {
        dst: u16,
        name: u16,
        inits: u16,
        kind: u16,
    } = 231,
    /// Ends the decorator invocation that created the context in `ctx`
    /// (`NewDecoratorContext`). Afterwards `context.addInitializer` throws a `TypeError`.
    CloseDecoratorContext {
        ctx: u16,
    } = 233,
    /// Calls each function in the array `list` with the `this` value in `this_reg`. When
    /// `chain` is not zero, each call receives `val`, and `val` takes the result of each
    /// call (the initializers that field decorators return). Otherwise the calls have no
    /// arguments and `val` stays unchanged (the initializers that `addInitializer` adds).
    RunInitializers {
        list: u16,
        this_reg: u16,
        val: u16,
        chain: u16,
    } = 232,

    // Closures, calls & exceptions
    MakeClosure {
        dst: u16,
        proto_id: u32,
    } = 65,
    Call {
        dst: u16,
        callee: u16,
        args_start: u16,
        argc: u16,
    } = 66,
    CallWithThis {
        dst: u16,
        callee: u16,
        this_reg: u16,
        args_start: u16,
        argc: u16,
    } = 97,
    /// Call of `callee` that is a direct eval (ECMA-262 PerformEval with `direct = true`)
    /// when `callee` is the realm's `%eval%` intrinsic, and a plain call otherwise.
    ///
    /// `ctx` is an index into `CompiledModule::strings` holding the static context of the
    /// call site, encoded by [`DirectEvalContext::encode`]. When the context lists bindings
    /// ([`DirectEvalContext::bindings`]), the first of the `argc` arguments is an environment
    /// closure whose upvalues are the cells of these bindings, and the arguments of the call
    /// follow it.
    DirectEval {
        dst: u16,
        callee: u16,
        args_start: u16,
        argc: u16,
        ctx: u32,
    } = 119,
    /// `dst = ToNumeric(src)`: a BigInt stays a BigInt, and any other value becomes a
    /// Number. A postfix `++` or `--` returns this value.
    ToNumeric {
        dst: u16,
        src: u16,
    } = 121,
    /// `dst` = the base of a super property reference: the [[Prototype]] of the
    /// [[HomeObject]] of the running function (ECMA-262 `GetSuperBase`). The value can be
    /// `null`, or `undefined` when the function has no [[HomeObject]].
    GetSuperBase {
        dst: u16,
    } = 192,
    /// `GetValue` of a super property reference: `dst = base.[[Get]](ToPropertyKey(key),
    /// this)`, where `base` is a value that `GetSuperBase` returned.
    ///
    /// Throws a `TypeError` when `base` is `null` or `undefined`.
    GetSuperRef {
        dst: u16,
        base: u16,
        key: u16,
    } = 193,
    /// `PutValue` of a super property reference: `base.[[Set]](ToPropertyKey(key), val,
    /// this)`, where `base` is a value that `GetSuperBase` returned.
    ///
    /// Throws a `TypeError` when `base` is `null` or `undefined`, or when the assignment
    /// fails and `strict` is not zero.
    SetSuperRef {
        base: u16,
        key: u16,
        val: u16,
        strict: u16,
    } = 194,
    /// Throws a `ReferenceError` with the message `msg`, an index into
    /// `CompiledModule::strings`.
    ThrowReferenceError {
        msg: u32,
    } = 195,
    CallMethod {
        dst: u16,
        obj: u16,
        key: u32,
        args_start: u16,
        argc: u16,
        ic: u32,
    } = 67,
    CallKnown {
        dst: u16,
        proto_id: u32,
        args_start: u16,
        argc: u16,
    } = 68,
    CallSpread {
        dst: u16,
        callee: u16,
        this_reg: u16,
        args_arr: u16,
    } = 69,
    Construct {
        dst: u16,
        callee: u16,
        args_start: u16,
        argc: u16,
    } = 70,
    /// `new callee(...args)`: constructs `callee` with the elements of the array in
    /// `args_arr` as the arguments. A `new` expression with a spread argument emits it.
    ConstructSpread {
        dst: u16,
        callee: u16,
        args_arr: u16,
    } = 250,
    Return {
        val: u16,
    } = 71,
    Throw {
        val: u16,
    } = 72,
    // Iteration, generators & async/await
    GetIterator {
        dst: u16,
        src: u16,
        is_async: bool,
    } = 98,
    IterStep {
        dst_val: u16,
        dst_done: u16,
        iter: u16,
    } = 99,
    IterClose {
        iter: u16,
    } = 100,
    /// Suspends the generator with `val` and writes the resumption value to `dst`.
    ///
    /// The first `Yield` of a generator function ends its parameter binding. The VM runs
    /// the function up to it when the function is called, and the resumption value of
    /// that `Yield` is discarded.
    Yield {
        dst: u16,
        val: u16,
    } = 101,
    Await {
        dst: u16,
        val: u16,
    } = 102,
    NewRegExp {
        dst: u16,
        pattern: u32,
        flags: u32,
    } = 103,
    /// RegExp literal whose pattern references an exact UTF-16 constant.
    NewRegExpUtf16 {
        dst: u16,
        pattern: u32,
        flags: u32,
    } = 240,
    // ES Modules
    /// Loads the namespace object of the module that the static import `spec` names, or
    /// its deferred namespace object when `is_defer` is true (`import defer * as ns`).
    ImportModule {
        dst: u16,
        spec: u32,
        is_json: bool,
        is_defer: bool,
    } = 104,
    DynamicImport {
        dst: u16,
        spec: u16,
        opts: u16,
    } = 105,
    /// `import.source(spec, opts)`: `dst` is a promise for the source of the module that
    /// `spec` names. `opts` is `u16::MAX` when there is no options argument.
    DynamicImportSource {
        dst: u16,
        spec: u16,
        opts: u16,
    } = 210,
    /// `import.defer(spec, opts)`: `dst` is a promise for the deferred namespace object of
    /// the module that `spec` names. `opts` is `u16::MAX` when there is no options argument.
    DynamicImportDefer {
        dst: u16,
        spec: u16,
        opts: u16,
    } = 211,
    LoadImportMeta {
        dst: u16,
    } = 106,
    ExportBinding {
        name: u32,
        val: u16,
    } = 107,
    ReexportBinding {
        name: u32,
        ns: u16,
        src_name: u32,
    } = 109,
    ExportStar {
        ns: u16,
    } = 108,
    Nop = 73,
}

/// Compiled prototype for a single JavaScript function (or top-level script).
#[derive(Clone, Debug)]
pub struct FunctionProto {
    /// Index into `CompiledModule::strings`.
    pub name_str: u32,
    /// Declared parameter count (excluding rest parameter).
    pub arity: u16,
    /// Value of the function's `length` property: the number of parameters before the
    /// first parameter with an initializer or the rest parameter (ECMA-262
    /// ExpectedArgumentCount).
    pub length: u16,
    /// Whether the function has a `...rest` parameter at register `arity`.
    pub has_rest: bool,
    /// Whether this function is an arrow function (lexical `this`).
    pub is_arrow: bool,
    /// Whether this function is a generator (`function*`).
    pub is_generator: bool,
    /// Whether this function is async (`async function` / `async () =>`).
    pub is_async: bool,
    /// Whether this function is a method, getter, or setter of a class or an object
    /// literal. A method is not a constructor, and only a generator method has a
    /// `prototype` property.
    pub is_method: bool,
    /// Whether this function is the constructor of a class, written or implicit. A call
    /// without `new` throws a `TypeError` before the body runs.
    pub is_class_constructor: bool,
    /// Whether this function references the `arguments` object.
    pub uses_arguments: bool,
    /// Whether the arguments object of this function is a mapped arguments object
    /// (ECMA-262 CreateMappedArgumentsObject). The function is then non-strict and has a
    /// simple parameter list. Each parameter in [`Self::captured_params`] whose index is
    /// below the argument count is mapped to its local cell.
    pub mapped_arguments: bool,
    /// Whether this function is strict mode code. A failed assignment in strict mode code
    /// throws (ECMA-262 PutValue).
    pub strict: bool,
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
    /// Byte range of the source text of this function in [`CompiledModule::source`], for
    /// `Function.prototype.toString`. An empty range means that the function has no source
    /// text, which is the case for the top-level code and for compiler-generated functions.
    pub source: SourceRange,
    /// Flat instruction stream.
    pub code: Vec<Instr>,
}

/// Half-open byte range into [`CompiledModule::source`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceRange {
    pub start: u32,
    pub end: u32,
}

impl SourceRange {
    /// Returns whether the range holds no source text.
    pub fn is_empty(self) -> bool {
        self.start >= self.end
    }
}

/// Static ES module dependency specifier (`import`, `export ... from`, `export * from`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleDep {
    /// Specifier string index into `CompiledModule::strings`.
    pub spec: u32,
    /// Whether this import carries `with { type: "json" }`.
    pub is_json: bool,
    /// Whether this import is in the defer phase (`import defer * as ns from "m"`).
    pub is_defer: bool,
}

/// Name field of a [`ModuleRecord`] entry that names no binding: the namespace object of a
/// namespace import, or all exports of `export * as ns from "m"`.
pub const MODULE_NAME_ALL: u32 = u32::MAX;

/// Name field of a [`ModuleRecord`] entry that names the deferred namespace object of the
/// requested module: the import name of `import defer * as ns from "m"`, and the import name
/// of a re-export of such a binding.
pub const MODULE_NAME_DEFERRED: u32 = u32::MAX - 1;

/// Import entry of a module record (ECMA-262 ImportEntry Record).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleImportEntry {
    /// Specifier string index of the requested module.
    pub request: u32,
    /// Imported export name string index, [`MODULE_NAME_ALL`] for `import * as ns`, or
    /// [`MODULE_NAME_DEFERRED`] for `import defer * as ns`.
    pub import_name: u32,
}

/// Local export entry of a module record (ECMA-262 ExportEntry Record without a module request).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleLocalExport {
    /// Exported name string index.
    pub export_name: u32,
    /// Local binding name string index.
    pub local_name: u32,
}

/// Indirect export entry of a module record (`export { a as b } from "m"`, `export * as ns
/// from "m"`, or `export { a }` of an imported binding `a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleIndirectExport {
    /// Exported name string index.
    pub export_name: u32,
    /// Specifier string index of the requested module.
    pub request: u32,
    /// Export name string index in the requested module, [`MODULE_NAME_ALL`] for
    /// `export * as ns`, or [`MODULE_NAME_DEFERRED`] for a re-export of a deferred namespace
    /// import.
    pub import_name: u32,
}

/// Static import and export entries of a Source Text Module Record. The runtime resolves them
/// when it links the module graph, before any module code runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModuleRecord {
    /// Import entries for named, default, and namespace imports.
    pub imports: Vec<ModuleImportEntry>,
    /// Exports of bindings that the module declares.
    pub local_exports: Vec<ModuleLocalExport>,
    /// Exports that forward a binding of another module.
    pub indirect_exports: Vec<ModuleIndirectExport>,
    /// Specifier string indices of `export * from "m"`.
    pub star_exports: Vec<u32>,
    /// Whether the module body contains a top-level `await`, including `for await` and the
    /// asynchronous disposal of `await using` (ECMA-262 [[HasTLA]]). The compiler records
    /// it before optimization, which can remove an unreachable `await`.
    pub has_top_level_await: bool,
}

impl ModuleRecord {
    /// Returns `true` if the record has no entries.
    pub fn is_empty(&self) -> bool {
        self.imports.is_empty()
            && self.local_exports.is_empty()
            && self.indirect_exports.is_empty()
            && self.star_exports.is_empty()
            && !self.has_top_level_await
    }
}

/// Complete ahead-of-time compiled module ready for VM execution, Cranelift AOT
/// codegen, or `.sjec` serialization.
#[derive(Clone, Debug)]
pub struct CompiledModule {
    /// Source text of the module. The [`FunctionProto::source`] ranges index into it. It is
    /// empty when the module keeps no source text, for example for TypeScript modules, whose
    /// source differs from the code that runs.
    pub source: String,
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
    /// Static import and export entries (empty for scripts).
    pub module_record: ModuleRecord,
}

/// Top-level declarations of a script or of eval code whose variable environment is the
/// global environment (ECMA-262 GlobalDeclarationInstantiation and
/// EvalDeclarationInstantiation).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlobalDeclarations {
    /// Whether the code is eval code. Its `var` and function bindings are then deletable,
    /// and it declares no global lexical bindings.
    pub eval: bool,
    /// Names of the top-level `let`, `const`, and `class` declarations, with `true` for
    /// `const`. Eval code has none: it keeps its lexical bindings in its own environment.
    pub lexical: Vec<(String, bool)>,
    /// Names of the top-level function declarations.
    pub functions: Vec<String>,
    /// Names of the `var` declarations that are not also function names.
    pub vars: Vec<String>,
    /// Names of the block-level functions that Annex B.3.2 also binds as `var`, when no
    /// other declaration has the name.
    pub annex_b_functions: Vec<String>,
}

impl GlobalDeclarations {
    /// Encodes the declarations as a string for `Instr::DeclareGlobals::decls`.
    pub fn encode(&self) -> String {
        let mut out = String::from(if self.eval { "e" } else { "s" });
        let mut push = |kind: char, name: &str| {
            // An identifier never contains a space.
            out.push(' ');
            out.push(kind);
            out.push_str(name);
        };
        for (name, is_const) in &self.lexical {
            push(if *is_const { 'c' } else { 'l' }, name);
        }
        for name in &self.functions {
            push('f', name);
        }
        for name in &self.vars {
            push('v', name);
        }
        for name in &self.annex_b_functions {
            push('b', name);
        }
        out
    }

    /// Decodes declarations encoded by [`Self::encode`].
    pub fn decode(encoded: &str) -> Self {
        let mut parts = encoded.split(' ');
        let flags = parts.next();
        let mut decls = Self {
            eval: flags == Some("e"),
            ..Self::default()
        };
        for part in parts {
            let mut chars = part.chars();
            let kind = chars.next();
            let name = chars.as_str().to_owned();
            match kind {
                Some('c') => decls.lexical.push((name, true)),
                Some('l') => decls.lexical.push((name, false)),
                Some('f') => decls.functions.push(name),
                Some('v') => decls.vars.push(name),
                Some('b') => decls.annex_b_functions.push(name),
                _ => {}
            }
        }
        decls
    }

    /// Whether the declarations create no binding.
    pub fn is_empty(&self) -> bool {
        self.lexical.is_empty()
            && self.functions.is_empty()
            && self.vars.is_empty()
            && self.annex_b_functions.is_empty()
    }
}

/// Static context of a direct eval call site (ECMA-262 PerformEval with `direct = true`).
///
/// The compiler records it for each `eval(...)` call, and the runtime applies it when the
/// callee is `%eval%`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirectEvalContext {
    /// Whether the code that contains the call is strict mode code. The eval code is then
    /// strict mode code too.
    pub strict: bool,
    /// Whether the call is in a class field initializer, outside any nested non-arrow function.
    /// The eval code then must not reference `arguments`.
    pub in_class_field_initializer: bool,
    /// Whether the variable environment of the call is the environment of a function, not
    /// the global environment.
    pub function_var_env: bool,
    /// Names bound in the environments between the lexical environment and the variable
    /// environment of the call (ECMA-262 EvalDeclarationInstantiation step 3). Non-strict eval
    /// code must not declare any of these names with `var` or a function declaration.
    pub lexical_names: Vec<String>,
    /// The bindings that the eval code can see around the call, from the outermost to the
    /// innermost environment. The upvalues of the environment closure in the call are the
    /// cells of these bindings, in this order.
    pub bindings: Vec<EvalBinding>,
}

/// A binding around a direct eval call that the eval code can access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalBinding {
    pub name: String,
    pub kind: EvalBindingKind,
    /// Nesting level of the function that declares the binding, from 1 for the outermost
    /// function. A binding of a function hides the variables that eval code declared in an
    /// outer function.
    pub level: u32,
    /// Whether the binding is in the variable environment of the function that contains the
    /// call. A `var` or function declaration in the eval code then reuses the binding.
    pub own: bool,
    /// Whether the binding is a parameter of a function with parameter expressions. The body
    /// of such a function has a separate variable environment, so the variable object of the
    /// function hides the parameter, and the binding is not `own`.
    pub param: bool,
    /// The names under which a module exports the binding. Eval code that assigns to the
    /// binding updates them, like the code of the module does.
    pub exports: Vec<String>,
}

/// How eval code can use an [`EvalBinding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalBindingKind {
    Mutable,
    Const,
    /// The immutable binding of the name of a function expression.
    FunctionName,
    /// The object that holds the variables that direct eval code declared in a function. Its
    /// cell holds an object without prototype, and the name is not an identifier.
    VarObject,
}

impl EvalBindingKind {
    fn to_char(self) -> char {
        match self {
            Self::Mutable => 'm',
            Self::Const => 'c',
            Self::FunctionName => 'n',
            Self::VarObject => 'o',
        }
    }

    fn from_char(c: char) -> Option<Self> {
        Some(match c {
            'm' => Self::Mutable,
            'c' => Self::Const,
            'n' => Self::FunctionName,
            'o' => Self::VarObject,
            _ => return None,
        })
    }
}

impl DirectEvalContext {
    const STRICT: u8 = 1;
    const IN_CLASS_FIELD_INITIALIZER: u8 = 2;
    const FUNCTION_VAR_ENV: u8 = 4;
    /// Prefix of a binding in the encoded context. An identifier does not start with it.
    const BINDING_PREFIX: char = '@';
    /// Separates the export names from the name of a binding. An identifier does not contain
    /// it.
    const EXPORT_SEPARATOR: char = '~';

    /// Appends the export name `name` to `out` without the characters that separate the
    /// parts of the context.
    fn escape_export(name: &str, out: &mut String) {
        for ch in name.chars() {
            match ch {
                '%' => out.push_str("%25"),
                ' ' => out.push_str("%20"),
                '~' => out.push_str("%7E"),
                _ => out.push(ch),
            }
        }
    }

    fn unescape_export(name: &str) -> String {
        name.replace("%20", " ")
            .replace("%7E", "~")
            .replace("%25", "%")
    }

    /// Encodes the context as a string for `Instr::DirectEval::ctx`.
    pub fn encode(&self) -> String {
        let mut flags = 0;
        if self.strict {
            flags |= Self::STRICT;
        }
        if self.in_class_field_initializer {
            flags |= Self::IN_CLASS_FIELD_INITIALIZER;
        }
        if self.function_var_env {
            flags |= Self::FUNCTION_VAR_ENV;
        }
        let mut out = String::from(char::from(b'0' + flags));
        for name in &self.lexical_names {
            // An identifier never contains a space.
            out.push(' ');
            out.push_str(name);
        }
        for binding in &self.bindings {
            out.push(' ');
            out.push(Self::BINDING_PREFIX);
            out.push(binding.kind.to_char());
            out.push(match (binding.own, binding.param) {
                (true, _) => 'o',
                (false, true) => 'p',
                (false, false) => '-',
            });
            out.push_str(&binding.level.to_string());
            out.push(':');
            out.push_str(&binding.name);
            for export in &binding.exports {
                out.push(Self::EXPORT_SEPARATOR);
                Self::escape_export(export, &mut out);
            }
        }
        out
    }

    /// Decodes a context encoded by [`Self::encode`].
    pub fn decode(encoded: &str) -> Self {
        let mut parts = encoded.split(' ');
        let flags = parts
            .next()
            .and_then(|f| f.bytes().next())
            .map_or(0, |b| b.wrapping_sub(b'0'));
        let mut lexical_names = Vec::new();
        let mut bindings = Vec::new();
        for part in parts {
            match part.strip_prefix(Self::BINDING_PREFIX) {
                Some(binding) => bindings.extend(Self::decode_binding(binding)),
                None => lexical_names.push(part.to_owned()),
            }
        }
        Self {
            strict: flags & Self::STRICT != 0,
            in_class_field_initializer: flags & Self::IN_CLASS_FIELD_INITIALIZER != 0,
            function_var_env: flags & Self::FUNCTION_VAR_ENV != 0,
            lexical_names,
            bindings,
        }
    }

    fn decode_binding(encoded: &str) -> Option<EvalBinding> {
        let mut chars = encoded.chars();
        let kind = EvalBindingKind::from_char(chars.next()?)?;
        let owner = chars.next()?;
        let (level, rest) = chars.as_str().split_once(':')?;
        let mut parts = rest.split(Self::EXPORT_SEPARATOR);
        let name = parts.next()?;
        let exports = parts.map(Self::unescape_export).collect();
        Some(EvalBinding {
            name: name.to_owned(),
            kind,
            level: level.parse().ok()?,
            own: owner == 'o',
            param: owner == 'p',
            exports,
        })
    }
}
