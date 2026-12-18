//! Register-based bytecode VM with flat register stack and monomorphic inline caches.

use std::{
    collections::{HashMap, VecDeque},
    hint::cold_path,
    path::Path,
};

use sje_compiler::{CompiledModule, ConstValue, Instr, compile_module_source, compile_source};
use sje_runtime::{
    AsyncGenRequest, ExoticObject, FastObjectView, GeneratorResumeKind, GeneratorState,
    GeneratorStatus, Heap, JsClosure, JsError, JsInvoker, JsResult, NativeFn, PrivateSlot,
    PromiseReaction, PromiseStatus, PropKey, ShapeIc, UpvalueId, from_usize_len,
    promise_iter::{error_to_js_value, invoke_promise_resolver, make_iter_result},
};
use sje_value::{FuncId, JsValue, ObjId, StrId};
use smallvec::SmallVec;

use crate::packed::{
    OP_ADD, OP_ADD_INT_IMM, OP_ARRAY_PUSH, OP_BIT_AND, OP_BIT_NOT, OP_BIT_OR, OP_BIT_XOR, OP_CALL,
    OP_CALL_KNOWN, OP_CALL_METHOD, OP_CALL_PUSH_1, OP_CONSTRUCT, OP_DEC, OP_DIV, OP_EQ, OP_GE,
    OP_GE_JUMP_FALSE_BACK, OP_GE_JUMP_FALSE_FWD, OP_GET_ELEM, OP_GET_GLOBAL, OP_GET_LENGTH,
    OP_GET_LOCAL_CELL, OP_GET_PROP, OP_GET_UPVAL, OP_GT, OP_GT_INT_IMM_JUMP_FALSE_BACK,
    OP_GT_INT_IMM_JUMP_FALSE_FWD, OP_GT_JUMP_FALSE_BACK, OP_GT_JUMP_FALSE_FWD, OP_INC,
    OP_JUMP_BACK, OP_JUMP_FWD, OP_JUMP_IF_FALSE_BACK, OP_JUMP_IF_FALSE_FWD,
    OP_JUMP_IF_NOT_NULLISH_BACK, OP_JUMP_IF_NOT_NULLISH_FWD, OP_JUMP_IF_NULLISH_BACK,
    OP_JUMP_IF_NULLISH_FWD, OP_JUMP_IF_TRUE_BACK, OP_JUMP_IF_TRUE_FWD, OP_LE,
    OP_LE_JUMP_FALSE_BACK, OP_LE_JUMP_FALSE_FWD, OP_LOAD_CONST, OP_LOAD_FALSE, OP_LOAD_INT,
    OP_LOAD_NULL, OP_LOAD_THIS, OP_LOAD_TRUE, OP_LOAD_UNDEF, OP_LT, OP_LT_INT_IMM_JUMP_FALSE_BACK,
    OP_LT_INT_IMM_JUMP_FALSE_FWD, OP_LT_JUMP_FALSE_BACK, OP_LT_JUMP_FALSE_FWD, OP_MOVE, OP_MUL,
    OP_NE, OP_NEG, OP_NEW_ARRAY, OP_NEW_OBJECT, OP_NOP, OP_NOT, OP_REM, OP_RETURN, OP_SET_ELEM,
    OP_SET_GLOBAL, OP_SET_LOCAL_CELL, OP_SET_PROP, OP_SET_UPVAL, OP_SHL, OP_SHR, OP_SLOW,
    OP_STRICT_EQ, OP_STRICT_NE, OP_SUB, OP_SUB_INT_IMM, OP_USHR, PackedInstr, lower_function,
};

/// Extended VM-only inline cache state stored parallel to [`ShapeIc`] so
/// `#[repr(C)] ShapeIc` stays unchanged for `sje_aot`.
#[derive(Clone, Copy, Debug, Default)]
pub enum VmIcExt {
    #[default]
    None,
    /// 1-hop prototype-chain data property read cache.
    ProtoRead {
        gc_epoch: usize,
        recv_shape: u32,
        proto_oid: ObjId,
        proto_shape: u32,
        proto_slot: u32,
    },
    /// Monomorphic fast-shape transition store cache (adding a new own data property).
    TransitionStore {
        gc_epoch: usize,
        from_shape: u32,
        to_shape: u32,
        proto1: Option<(ObjId, u32)>,
        proto2: Option<(ObjId, u32)>,
    },
}

/// Runtime-prepared view of a [`CompiledModule`] with pre-interned strings,
/// pre-materialized `JsValue` constants, compact 8-byte lowered bytecode, and
/// per-function inline cache tables.
pub struct PreparedModule {
    pub module: CompiledModule,
    pub str_ids: Vec<StrId>,
    pub consts: Vec<JsValue>,
    pub ics: Vec<Vec<ShapeIc>>,
    pub ic_ext: Vec<Vec<VmIcExt>>,
    pub(crate) packed_code: Vec<Vec<PackedInstr>>,
    pub global_cache: Vec<(u64, JsValue)>,
    pub template_cache: Vec<JsValue>,
    pub call_key: StrId,
    pub construct_key: StrId,
}

impl PreparedModule {
    /// Interns all module strings, lowers per-function 8-byte bytecode, and
    /// materializes constants onto `heap`.
    pub fn prepare(module: CompiledModule, heap: &mut Heap) -> Self {
        let str_ids: Vec<StrId> = module.strings.iter().map(|s| heap.intern(s)).collect();
        let consts: Vec<JsValue> = module
            .constants
            .iter()
            .map(|c| match *c {
                ConstValue::Int(i) => JsValue::from_i32(i),
                ConstValue::Float(f) => JsValue::from_f64(f),
                ConstValue::Str(idx) => JsValue::from_str_id(str_ids[idx as usize]),
                ConstValue::Bool(b) => JsValue::from_bool(b),
                ConstValue::Null => JsValue::NULL,
                ConstValue::Undefined => JsValue::UNDEFINED,
                ConstValue::BigInt(idx) => {
                    let bi = sje_runtime::ops::parse_js_bigint_str(&module.strings[idx as usize])
                        .expect("valid compiled BigInt literal");
                    JsValue::from_bigint_id(heap.alloc_bigint(bi))
                }
            })
            .collect();
        let ics: Vec<Vec<ShapeIc>> = module
            .functions
            .iter()
            .map(|f| vec![ShapeIc::new(); f.ic_count as usize])
            .collect();
        let ic_ext: Vec<Vec<VmIcExt>> = module
            .functions
            .iter()
            .map(|f| vec![VmIcExt::None; f.ic_count as usize])
            .collect();
        let length_key = heap.well_known.length;
        let push_key = heap.well_known.push;
        let consts_len = consts.len();
        let packed_code: Vec<Vec<PackedInstr>> = module
            .functions
            .iter()
            .map(|f| lower_function(f, &str_ids, consts_len, length_key, push_key))
            .collect();
        let global_cache = vec![(0, JsValue::UNDEFINED); str_ids.len()];
        let template_cache = vec![JsValue::EMPTY; module.template_sites.len()];
        let call_key = heap.intern("__call__");
        let construct_key = heap.intern("__construct__");
        Self {
            module,
            str_ids,
            consts,
            ics,
            ic_ext,
            packed_code,
            global_cache,
            template_cache,
            call_key,
            construct_key,
        }
    }
}

#[derive(Default)]
struct FrameRareData {
    local_cells: SmallVec<[UpvalueId; 4]>,
    construct_obj: Option<ObjId>,
    new_target: JsValue,
    arguments_obj: Option<ObjId>,
    with_stack: Vec<ObjId>,
    active_gen: Option<ObjId>,
    module_exports: Option<ObjId>,
}

struct CallFrame {
    proto_id: u32,
    closure_id: Option<FuncId>,
    base: usize,
    pc: usize,
    this_val: JsValue,
    ret_dst: Option<usize>,
    rare: Option<Box<FrameRareData>>,
}

impl CallFrame {
    #[inline]
    fn rare_mut(&mut self) -> &mut FrameRareData {
        self.rare.get_or_insert_with(|| {
            Box::new(FrameRareData {
                new_target: JsValue::UNDEFINED,
                ..Default::default()
            })
        })
    }

    #[inline]
    fn construct_obj(&self) -> Option<ObjId> {
        self.rare.as_ref().and_then(|r| r.construct_obj)
    }

    #[inline]
    fn new_target(&self) -> JsValue {
        self.rare
            .as_ref()
            .map_or(JsValue::UNDEFINED, |r| r.new_target)
    }

    #[inline]
    fn active_gen(&self) -> Option<ObjId> {
        self.rare.as_ref().and_then(|r| r.active_gen)
    }

    #[inline]
    fn module_exports(&self) -> Option<ObjId> {
        self.rare.as_ref().and_then(|r| r.module_exports)
    }
}

enum FrameOutcome {
    Returned(JsValue),
    Yielded(JsValue),
    Awaited(JsValue),
}

enum InnerExit {
    CallKnown {
        dst: u8,
        args_start: u8,
        argc: u8,
        proto_id: u32,
    },
    Call {
        dst: u8,
        callee: u8,
        args_start: u8,
        argc: u32,
    },
    CallMethod(u32),
    Construct {
        dst: u8,
        callee: u8,
        args_start: u8,
        argc: u32,
    },
    Return(JsValue),
    Slow(u32),
    Orig(u32),
    GcSafepoint,
}

#[inline(always)]
fn fast_less_than(heap: &Heap, a: JsValue, b: JsValue) -> bool {
    if a.is_i32() && b.is_i32() {
        a.as_i32_unchecked() < b.as_i32_unchecked()
    } else if a.is_number() && b.is_number() {
        a.as_number().unwrap() < b.as_number().unwrap()
    } else {
        less_than_slow(heap, a, b)
    }
}

#[inline(always)]
fn fast_less_eq(heap: &Heap, a: JsValue, b: JsValue) -> bool {
    if a.is_i32() && b.is_i32() {
        a.as_i32_unchecked() <= b.as_i32_unchecked()
    } else if a.is_number() && b.is_number() {
        a.as_number().unwrap() <= b.as_number().unwrap()
    } else {
        less_eq_slow(heap, a, b)
    }
}

#[cold]
#[inline(never)]
fn less_than_slow(heap: &Heap, a: JsValue, b: JsValue) -> bool {
    heap.less_than(a, b)
}

#[cold]
#[inline(never)]
fn less_eq_slow(heap: &Heap, a: JsValue, b: JsValue) -> bool {
    heap.less_eq(a, b)
}

struct LinkedModule {
    key: String,
    ns: ObjId,
    init_proto: u32,
    deps: Vec<String>,
}

enum ModuleEvalState {
    Linked,
    Instantiated { eval_fn: JsValue, deps: Vec<String> },
    Evaluating { eval_fn: JsValue },
    Evaluated,
    Failed(JsError),
}

/// High-performance register bytecode virtual machine.
pub struct Vm {
    pub prepared: PreparedModule,
    regs: Vec<JsValue>,
    frames: Vec<CallFrame>,
    module_cache: HashMap<String, ObjId>,
    module_key_by_ns: HashMap<ObjId, String>,
    module_meta: HashMap<String, ObjId>,
    virtual_modules: HashMap<String, String>,
    module_stack: Vec<String>,
    temp_roots: Vec<ObjId>,
    module_states: HashMap<String, ModuleEvalState>,
}

impl Vm {
    /// Prepares `module` on `heap` and creates a VM ready for execution.
    pub fn new(module: CompiledModule, heap: &mut Heap) -> Self {
        let prepared = PreparedModule::prepare(module, heap);
        Self {
            prepared,
            regs: Vec::with_capacity(4096),
            frames: Vec::with_capacity(128),
            module_cache: HashMap::new(),
            module_key_by_ns: HashMap::new(),
            module_meta: HashMap::new(),
            virtual_modules: HashMap::new(),
            module_stack: Vec::new(),
            temp_roots: Vec::new(),
            module_states: HashMap::new(),
        }
    }

    /// Registers an in-memory ES module source under `specifier` (used by tests and embedders).
    pub fn register_virtual_module(
        &mut self,
        specifier: impl Into<String>,
        source: impl Into<String>,
    ) {
        self.virtual_modules.insert(specifier.into(), source.into());
    }

    /// Executes the prepared module as an ES Module with `entry_path` as its referrer key,
    /// returning its module namespace object.
    pub fn run_module(&mut self, heap: &mut Heap, entry_path: &str) -> JsResult<ObjId> {
        let key = self.canonical_entry_key(entry_path);
        let root_deps: Vec<(String, bool)> = self
            .prepared
            .module
            .module_deps
            .iter()
            .map(|d| {
                (
                    self.prepared.module.strings[d.spec as usize].clone(),
                    d.is_json,
                )
            })
            .collect();
        let ns = self.alloc_module_namespace(heap);
        self.module_cache.insert(key.clone(), ns);
        self.module_key_by_ns.insert(ns, key.clone());
        self.module_states
            .insert(key.clone(), ModuleEvalState::Linked);
        let mut newly_cached = vec![(key.clone(), ns)];
        let mut linked = Vec::new();
        let dep_keys =
            match self.link_module_deps(heap, &key, &root_deps, &mut linked, &mut newly_cached) {
                Ok(dep_keys) => dep_keys,
                Err(err) => {
                    self.rollback_modules(&newly_cached);
                    return Err(err);
                }
            };
        linked.push(LinkedModule {
            key: key.clone(),
            ns,
            init_proto: 0,
            deps: dep_keys,
        });
        self.instantiate_and_evaluate_modules(heap, &linked, &newly_cached, &key)?;
        if heap.has_pending_microtask_work() {
            heap.drain_microtasks(self)?;
        }
        Ok(ns)
    }

    fn alloc_module_namespace(&self, heap: &mut Heap) -> ObjId {
        heap.alloc_module_namespace()
    }

    fn canonical_entry_key(&self, entry_path: &str) -> String {
        if self.virtual_modules.contains_key(entry_path)
            || entry_path.starts_with('<')
            || !Path::new(entry_path).exists()
        {
            return entry_path.to_owned();
        }
        std::fs::canonicalize(entry_path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| entry_path.to_owned())
    }

    fn current_module_key(&self) -> Option<&str> {
        for frame in self.frames.iter().rev() {
            if let Some(ns) = frame.module_exports()
                && let Some(key) = self.module_key_by_ns.get(&ns)
            {
                return Some(key.as_str());
            }
        }
        self.module_stack.last().map(String::as_str)
    }

    fn resolve_module_key(&self, spec: &str) -> String {
        self.resolve_module_key_with_referrer(spec, self.current_module_key())
    }

    fn resolve_module_key_with_referrer(&self, spec: &str, referrer: Option<&str>) -> String {
        if self.virtual_modules.contains_key(spec) || self.module_cache.contains_key(spec) {
            return spec.to_owned();
        }
        if let Some(referrer) = referrer
            && (spec.starts_with("./") || spec.starts_with("../"))
        {
            let joined = normalize_relative_spec(referrer, spec);
            if self.virtual_modules.contains_key(&joined) || self.module_cache.contains_key(&joined)
            {
                return joined;
            }
            for ext in [".js", ".mjs", ".json"] {
                let candidate = format!("{joined}{ext}");
                if self.virtual_modules.contains_key(&candidate)
                    || self.module_cache.contains_key(&candidate)
                {
                    return candidate;
                }
            }
            let fs_path = Path::new(&joined);
            if fs_path.exists() {
                return std::fs::canonicalize(fs_path)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or(joined);
            }
            for ext in [".js", ".mjs", ".json"] {
                let candidate = format!("{joined}{ext}");
                if Path::new(&candidate).exists() {
                    return std::fs::canonicalize(&candidate)
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or(candidate);
                }
            }
            return joined;
        }
        let fs_path = Path::new(spec);
        if fs_path.exists() {
            return std::fs::canonicalize(fs_path)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| spec.to_owned());
        }
        spec.to_owned()
    }

    fn rollback_modules(&mut self, entries: &[(String, ObjId)]) {
        for (key, ns) in entries {
            self.module_cache.remove(key);
            self.module_key_by_ns.remove(ns);
            self.module_states.remove(key);
        }
    }

    fn link_module_deps(
        &mut self,
        heap: &mut Heap,
        referrer: &str,
        deps: &[(String, bool)],
        linked: &mut Vec<LinkedModule>,
        newly_cached: &mut Vec<(String, ObjId)>,
    ) -> JsResult<Vec<String>> {
        let mut dep_keys = Vec::with_capacity(deps.len());
        for (spec, is_json) in deps {
            let dep_key = self.resolve_module_key_with_referrer(spec, Some(referrer));
            self.link_module_recursive(heap, &dep_key, spec, *is_json, linked, newly_cached)?;
            dep_keys.push(dep_key);
        }
        Ok(dep_keys)
    }

    fn link_module_recursive(
        &mut self,
        heap: &mut Heap,
        key: &str,
        spec_for_err: &str,
        is_json: bool,
        linked: &mut Vec<LinkedModule>,
        newly_cached: &mut Vec<(String, ObjId)>,
    ) -> JsResult<ObjId> {
        if let Some(&ns) = self.module_cache.get(key) {
            return Ok(ns);
        }
        let source = if let Some(src) = self.virtual_modules.get(key) {
            src.clone()
        } else {
            std::fs::read_to_string(key)
                .map_err(|e| JsError::error(format!("Cannot load module '{spec_for_err}': {e}")))?
        };
        let ns = self.alloc_module_namespace(heap);
        self.module_cache.insert(key.to_owned(), ns);
        self.module_key_by_ns.insert(ns, key.to_owned());
        newly_cached.push((key.to_owned(), ns));

        if is_json || key.ends_with(".json") {
            let parsed = sje_runtime::json::json_parse(heap, &source)?;
            let def_key = heap.intern("default");
            heap.set_object_prop(ns, def_key, parsed);
            self.module_states
                .insert(key.to_owned(), ModuleEvalState::Evaluated);
            return Ok(ns);
        }

        self.module_states
            .insert(key.to_owned(), ModuleEvalState::Linked);
        let compiled =
            compile_module_source(&source, key).map_err(|e| JsError::syntax_error(e.message))?;
        let deps: Vec<(String, bool)> = compiled
            .module_deps
            .iter()
            .map(|d| (compiled.strings[d.spec as usize].clone(), d.is_json))
            .collect();
        let init_proto = self.append_module(compiled, heap);

        let dep_keys = self.link_module_deps(heap, key, &deps, linked, newly_cached)?;
        linked.push(LinkedModule {
            key: key.to_owned(),
            ns,
            init_proto,
            deps: dep_keys,
        });
        Ok(ns)
    }

    fn instantiate_and_evaluate_modules(
        &mut self,
        heap: &mut Heap,
        linked: &[LinkedModule],
        newly_cached: &[(String, ObjId)],
        root_key: &str,
    ) -> JsResult<()> {
        // Phase 1b: Instantiate every newly linked module before evaluating any body.
        for m in linked {
            self.module_stack.push(m.key.clone());
            let init_res = self.call_module_proto(heap, m.init_proto, m.ns);
            self.module_stack.pop();
            match init_res {
                Ok(eval_fn) => {
                    self.module_states.insert(
                        m.key.clone(),
                        ModuleEvalState::Instantiated {
                            eval_fn,
                            deps: m.deps.clone(),
                        },
                    );
                }
                Err(err) => {
                    self.rollback_modules(newly_cached);
                    return Err(err);
                }
            }
        }

        // Phase 2: Evaluate module bodies in DFS post-order (dependencies before dependents).
        self.evaluate_module_by_key(heap, root_key)
    }

    fn evaluate_module_by_key(&mut self, heap: &mut Heap, key: &str) -> JsResult<()> {
        let (eval_fn, deps) = match self.module_states.get(key) {
            Some(
                ModuleEvalState::Evaluated
                | ModuleEvalState::Evaluating { .. }
                | ModuleEvalState::Linked,
            )
            | None => return Ok(()),
            Some(ModuleEvalState::Failed(err)) => return Err(err.clone()),
            Some(ModuleEvalState::Instantiated { eval_fn, deps }) => (*eval_fn, deps.clone()),
        };

        // Keep `eval_fn` rooted while dependencies evaluate and block cyclic re-entry.
        self.module_states
            .insert(key.to_owned(), ModuleEvalState::Evaluating { eval_fn });

        for dep_key in &deps {
            if let Err(err) = self.evaluate_module_by_key(heap, dep_key) {
                self.module_states
                    .insert(key.to_owned(), ModuleEvalState::Failed(err.clone()));
                return Err(err);
            }
        }

        if let Some(fid) = eval_fn.as_func_id() {
            let eval_proto = heap.get_closure(fid).proto_id;
            self.module_stack.push(key.to_owned());
            let eval_res =
                self.call_proto(heap, eval_proto, Some(fid), JsValue::UNDEFINED, &[], None);
            self.module_stack.pop();
            if let Err(err) = eval_res {
                self.module_states
                    .insert(key.to_owned(), ModuleEvalState::Failed(err.clone()));
                return Err(err);
            }
        }

        self.module_states
            .insert(key.to_owned(), ModuleEvalState::Evaluated);
        Ok(())
    }

    fn load_module(&mut self, heap: &mut Heap, spec: &str, is_json: bool) -> JsResult<ObjId> {
        let key = self.resolve_module_key(spec);
        if let Some(&ns) = self.module_cache.get(&key) {
            self.evaluate_module_by_key(heap, &key)?;
            return Ok(ns);
        }
        let mut newly_cached = Vec::new();
        let mut linked = Vec::new();
        let ns = match self.link_module_recursive(
            heap,
            &key,
            spec,
            is_json,
            &mut linked,
            &mut newly_cached,
        ) {
            Ok(ns) => ns,
            Err(err) => {
                self.rollback_modules(&newly_cached);
                return Err(err);
            }
        };
        if !linked.is_empty() {
            self.instantiate_and_evaluate_modules(heap, &linked, &newly_cached, &key)?;
        }
        Ok(ns)
    }

    fn call_module_proto(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        ns: ObjId,
    ) -> JsResult<JsValue> {
        let entry_depth = self.frames.len();
        self.push_frame(heap, proto_id, None, JsValue::UNDEFINED, &[], None, None)?;
        if let Some(frame) = self.frames.last_mut() {
            frame.rare_mut().module_exports = Some(ns);
        }
        let result = self.run_loop_outcome(heap, entry_depth);
        if result.is_err() {
            while self.frames.len() > entry_depth {
                let frame = self.frames.pop().unwrap();
                self.regs.truncate(frame.base);
            }
        }
        match result? {
            FrameOutcome::Returned(v) | FrameOutcome::Yielded(v) | FrameOutcome::Awaited(v) => {
                Ok(v)
            }
        }
    }

    /// Appends another compiled module (from `eval()`, `Function()`, or ES modules)
    /// into `self.prepared`, rebasing all string/constant/function indices, and
    /// returns the appended module's entry `proto_id`.
    pub fn append_module(&mut self, mut module: CompiledModule, heap: &mut Heap) -> u32 {
        let str_off = self.prepared.str_ids.len() as u32;
        let const_off = self.prepared.consts.len() as u32;
        let fn_off = self.prepared.module.functions.len() as u32;
        let site_off = self.prepared.module.template_sites.len() as u32;

        let new_str_ids: Vec<StrId> = module.strings.iter().map(|s| heap.intern(s)).collect();
        let new_consts: Vec<JsValue> = module
            .constants
            .iter()
            .map(|c| match *c {
                ConstValue::Int(i) => JsValue::from_i32(i),
                ConstValue::Float(f) => JsValue::from_f64(f),
                ConstValue::Str(idx) => JsValue::from_str_id(new_str_ids[idx as usize]),
                ConstValue::Bool(b) => JsValue::from_bool(b),
                ConstValue::Null => JsValue::NULL,
                ConstValue::Undefined => JsValue::UNDEFINED,
                ConstValue::BigInt(idx) => {
                    let bi = sje_runtime::ops::parse_js_bigint_str(&module.strings[idx as usize])
                        .expect("valid compiled BigInt literal");
                    JsValue::from_bigint_id(heap.alloc_bigint(bi))
                }
            })
            .collect();

        for func in &mut module.functions {
            func.name_str += str_off;
            for instr in &mut func.code {
                rebase_instr(instr, str_off, const_off, fn_off, site_off);
            }
            self.prepared
                .ics
                .push(vec![ShapeIc::new(); func.ic_count as usize]);
            self.prepared
                .ic_ext
                .push(vec![VmIcExt::None; func.ic_count as usize]);
        }
        for (cooked, raw) in &mut module.template_sites {
            for idx in cooked {
                *idx += str_off;
            }
            for idx in raw {
                *idx += str_off;
            }
        }

        self.prepared.str_ids.extend(new_str_ids);
        self.prepared
            .global_cache
            .resize(self.prepared.str_ids.len(), (0, JsValue::UNDEFINED));
        self.prepared.consts.extend(new_consts);
        let length_key = heap.well_known.length;
        let push_key = heap.well_known.push;
        let consts_len = self.prepared.consts.len();
        for func in &module.functions {
            self.prepared.packed_code.push(lower_function(
                func,
                &self.prepared.str_ids,
                consts_len,
                length_key,
                push_key,
            ));
        }
        self.prepared.module.strings.extend(module.strings);
        self.prepared.module.constants.extend(module.constants);
        self.prepared.module.functions.extend(module.functions);
        self.prepared.template_cache.resize(
            self.prepared.module.template_sites.len() + module.template_sites.len(),
            JsValue::EMPTY,
        );
        self.prepared
            .module
            .template_sites
            .extend(module.template_sites);
        fn_off
    }

    /// Executes the module's top-level entry (`functions[0]`) and returns its completion value.
    pub fn run(&mut self, heap: &mut Heap) -> JsResult<JsValue> {
        let global_this = JsValue::from_obj_id(heap.global_obj);
        let res = self.call_proto(heap, 0, None, global_this, &[], None)?;
        if heap.has_pending_microtask_work() {
            heap.drain_microtasks(self)?;
        }
        Ok(res)
    }

    /// Executes a specific compiled function prototype directly.
    pub fn call_proto(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
        construct_obj: Option<ObjId>,
    ) -> JsResult<JsValue> {
        let (is_gen, is_async) = {
            let p = &self.prepared.module.functions[proto_id as usize];
            (p.is_generator, p.is_async)
        };
        if is_gen {
            return Ok(JsValue::from_obj_id(self.create_generator_object(
                heap, proto_id, closure_id, this_val, args, is_async, true,
            )));
        }
        if is_async {
            return self.start_async_function(heap, proto_id, closure_id, this_val, args);
        }
        let entry_depth = self.frames.len();
        self.push_frame(
            heap,
            proto_id,
            closure_id,
            this_val,
            args,
            None,
            construct_obj,
        )?;
        let result = self.run_loop_outcome(heap, entry_depth);
        if result.is_err() {
            // Unwind any remaining frames belonging to this invocation.
            while self.frames.len() > entry_depth {
                let frame = self.frames.pop().unwrap();
                self.regs.truncate(frame.base);
            }
        }
        match result? {
            FrameOutcome::Returned(v) => Ok(v),
            FrameOutcome::Yielded(v) | FrameOutcome::Awaited(v) => Ok(v),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_generator_object(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
        is_async: bool,
        is_generator: bool,
    ) -> ObjId {
        let proto = &self.prepared.module.functions[proto_id as usize];
        let mut regs = vec![JsValue::UNDEFINED; proto.num_regs as usize];
        let arity = proto.arity as usize;
        let copy_n = args.len().min(arity);
        if copy_n > 0 {
            regs[..copy_n].copy_from_slice(&args[..copy_n]);
        }
        if proto.has_rest {
            let rest = if args.len() > arity {
                args[arity..].to_vec()
            } else {
                Vec::new()
            };
            let arr_id = heap.alloc_array(rest);
            regs[arity] = JsValue::from_arr_id(arr_id);
        }
        let mut local_cells = SmallVec::new();
        if proto.num_local_cells > 0 {
            for _ in 0..proto.num_local_cells {
                local_cells.push(heap.alloc_upvalue(JsValue::UNDEFINED));
            }
            for &(param_reg, cell_slot) in &proto.captured_params {
                let val = regs[param_reg as usize];
                heap.set_upvalue(local_cells[cell_slot as usize], val);
            }
        }
        let arguments_obj = if proto.uses_arguments {
            Some(alloc_arguments_obj(heap, args))
        } else {
            None
        };
        let state = GeneratorState {
            proto_id,
            closure_id,
            this_val,
            regs,
            pc: 0,
            local_cells,
            arguments_obj,
            status: GeneratorStatus::SuspendedStart,
            is_async,
            is_generator,
            yield_dst: 0,
            pending_promise: None,
            async_queue: VecDeque::new(),
            awaiting_return_resume: false,
        };
        let obj_proto = if is_generator {
            if is_async {
                Some(heap.protos.async_generator_proto)
            } else {
                Some(heap.protos.generator_proto)
            }
        } else {
            None
        };
        heap.alloc_exotic_object(obj_proto, ExoticObject::Generator(Box::new(state)))
    }

    fn start_async_function(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        let gen_obj =
            self.create_generator_object(heap, proto_id, closure_id, this_val, args, true, false);
        let result_promise = heap.alloc_promise();
        Self::set_gen_pending_promise(heap, gen_obj, Some(result_promise));
        self.drive_async_frame(heap, gen_obj, result_promise, None)?;
        Ok(JsValue::from_obj_id(result_promise))
    }

    fn push_suspended_gen_frame(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        resume_val: Option<(JsValue, bool)>,
    ) -> JsResult<Option<JsError>> {
        let (
            proto_id,
            closure_id,
            this_val,
            mut regs,
            pc,
            local_cells,
            arguments_obj,
            yield_dst,
            was_yield,
        ) = {
            let Some(ExoticObject::Generator(g)) = heap.get_object_mut(gen_obj).exotic_mut() else {
                return Err(JsError::type_error("Incompatible generator receiver"));
            };
            let was_yield = matches!(
                g.status,
                GeneratorStatus::SuspendedYield | GeneratorStatus::SuspendedAwait
            );
            g.status = GeneratorStatus::Executing;
            (
                g.proto_id,
                g.closure_id,
                g.this_val,
                std::mem::take(&mut g.regs),
                g.pc,
                std::mem::take(&mut g.local_cells),
                g.arguments_obj,
                g.yield_dst,
                was_yield,
            )
        };
        let mut injected_err = None;
        if was_yield && let Some((val, is_throw)) = resume_val {
            if is_throw {
                injected_err = Some(JsError::Thrown(val));
            } else if (yield_dst as usize) < regs.len() {
                regs[yield_dst as usize] = val;
            }
        }
        let base = self.regs.len();
        self.regs.extend_from_slice(&regs);
        let module_exports = closure_id.and_then(|cid| heap.get_closure(cid).module_exports);
        self.frames.push(CallFrame {
            proto_id,
            closure_id,
            base,
            pc,
            this_val,
            ret_dst: None,
            rare: Some(Box::new(FrameRareData {
                local_cells,
                construct_obj: None,
                new_target: JsValue::UNDEFINED,
                arguments_obj,
                with_stack: Vec::new(),
                active_gen: Some(gen_obj),
                module_exports,
            })),
        });
        Ok(injected_err)
    }

    fn find_return_handler(&self, heap: &Heap, gen_obj: ObjId) -> Option<(usize, u16)> {
        let (proto_id, pc) = match heap.get_object(gen_obj).exotic() {
            Some(ExoticObject::Generator(g)) => (g.proto_id as usize, g.pc),
            _ => return None,
        };
        let handlers = &self.prepared.module.functions[proto_id].return_handlers;
        if handlers.is_empty() {
            return None;
        }
        let fault_pc = pc.saturating_sub(1) as u32;
        handlers
            .iter()
            .find(|h| fault_pc >= h.try_start && fault_pc < h.try_end)
            .map(|h| (h.handler_pc as usize, h.ret_reg))
    }

    fn push_suspended_gen_return_frame(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        val: JsValue,
        handler_pc: usize,
        ret_reg: u16,
    ) -> JsResult<()> {
        let (proto_id, closure_id, this_val, mut regs, local_cells, arguments_obj) = {
            let Some(ExoticObject::Generator(g)) = heap.get_object_mut(gen_obj).exotic_mut() else {
                return Err(JsError::type_error("Incompatible generator receiver"));
            };
            g.status = GeneratorStatus::Executing;
            (
                g.proto_id,
                g.closure_id,
                g.this_val,
                std::mem::take(&mut g.regs),
                std::mem::take(&mut g.local_cells),
                g.arguments_obj,
            )
        };
        if (ret_reg as usize) < regs.len() {
            regs[ret_reg as usize] = val;
        }
        let base = self.regs.len();
        self.regs.extend_from_slice(&regs);
        let module_exports = closure_id.and_then(|cid| heap.get_closure(cid).module_exports);
        self.frames.push(CallFrame {
            proto_id,
            closure_id,
            base,
            pc: handler_pc,
            this_val,
            ret_dst: None,
            rare: Some(Box::new(FrameRareData {
                local_cells,
                construct_obj: None,
                new_target: JsValue::UNDEFINED,
                arguments_obj,
                with_stack: Vec::new(),
                active_gen: Some(gen_obj),
                module_exports,
            })),
        });
        Ok(())
    }

    fn set_gen_pending_promise(heap: &mut Heap, gen_obj: ObjId, promise: Option<ObjId>) {
        if let Some(ExoticObject::Generator(g)) = heap.get_object_mut(gen_obj).exotic_mut() {
            g.pending_promise = promise;
        }
    }

    fn mark_gen_completed(heap: &mut Heap, gen_obj: ObjId) {
        if let Some(ExoticObject::Generator(g)) = heap.get_object_mut(gen_obj).exotic_mut() {
            g.status = GeneratorStatus::Completed;
            g.regs.clear();
            g.local_cells.clear();
            g.pending_promise = None;
            g.awaiting_return_resume = false;
        }
    }

    fn drive_async_frame(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        result_promise: ObjId,
        resume_val: Option<(JsValue, bool)>,
    ) -> JsResult<()> {
        Self::set_gen_pending_promise(heap, gen_obj, Some(result_promise));
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        self.temp_roots.push(result_promise);
        let res = self.drive_async_frame_inner(heap, gen_obj, result_promise, resume_val);
        self.temp_roots.truncate(root_len);
        res
    }

    fn drive_async_frame_inner(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        result_promise: ObjId,
        resume_val: Option<(JsValue, bool)>,
    ) -> JsResult<()> {
        let entry_depth = self.frames.len();
        let injected = self.push_suspended_gen_frame(heap, gen_obj, resume_val)?;
        let outcome = if let Some(err) = injected {
            if self.handle_exception(heap, &err, entry_depth) {
                self.run_loop_outcome(heap, entry_depth)
            } else {
                while self.frames.len() > entry_depth {
                    let frame = self.frames.pop().unwrap();
                    self.regs.truncate(frame.base);
                }
                Err(err)
            }
        } else {
            self.run_loop_outcome(heap, entry_depth)
        };
        match outcome {
            Ok(FrameOutcome::Returned(v)) => {
                Self::mark_gen_completed(heap, gen_obj);
                heap.resolve_promise(self, result_promise, v)?;
            }
            Ok(FrameOutcome::Awaited(v)) => {
                let awaited_p = heap.promise_resolve_value(self, v)?;
                heap.attach_promise_reaction(
                    awaited_p,
                    PromiseReaction::ResumeAsync {
                        gen_obj,
                        promise_id: result_promise,
                    },
                );
            }
            Ok(FrameOutcome::Yielded(v)) => {
                // Async generator yielded a value while resolving a pending `.next()` promise.
                Self::set_gen_pending_promise(heap, gen_obj, None);
                let iter_res = make_iter_result(heap, v, false);
                heap.resolve_promise(self, result_promise, iter_res)?;
            }
            Err(e) => {
                while self.frames.len() > entry_depth {
                    let frame = self.frames.pop().unwrap();
                    self.regs.truncate(frame.base);
                }
                Self::mark_gen_completed(heap, gen_obj);
                let ev = error_to_js_value(heap, e);
                heap.reject_promise(result_promise, ev);
            }
        }
        Ok(())
    }

    fn pop_async_gen_request(heap: &mut Heap, gen_obj: ObjId) -> Option<AsyncGenRequest> {
        if let Some(ExoticObject::Generator(g)) = heap.get_object_mut(gen_obj).exotic_mut() {
            g.async_queue.pop_front()
        } else {
            None
        }
    }

    fn step_async_gen(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        is_throw: bool,
    ) -> JsResult<()> {
        Self::set_gen_pending_promise(heap, gen_obj, Some(promise_id));
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        self.temp_roots.push(promise_id);
        let res = self.resume_async_gen_inner(heap, gen_obj, promise_id, val, is_throw);
        self.temp_roots.truncate(root_len);
        res
    }

    fn step_async_gen_return(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        handler_pc: usize,
        ret_reg: u16,
    ) -> JsResult<()> {
        Self::set_gen_pending_promise(heap, gen_obj, Some(promise_id));
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        self.temp_roots.push(promise_id);
        let entry_depth = self.frames.len();
        let res = (|| -> JsResult<()> {
            self.push_suspended_gen_return_frame(heap, gen_obj, val, handler_pc, ret_reg)?;
            let outcome = self.run_loop_outcome(heap, entry_depth);
            self.finish_async_gen_outcome(heap, gen_obj, promise_id, entry_depth, outcome)
        })();
        self.temp_roots.truncate(root_len);
        res
    }

    fn resume_async_gen_inner(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        is_throw: bool,
    ) -> JsResult<()> {
        let entry_depth = self.frames.len();
        let injected = self.push_suspended_gen_frame(heap, gen_obj, Some((val, is_throw)))?;
        let outcome = if let Some(err) = injected {
            if self.handle_exception(heap, &err, entry_depth) {
                self.run_loop_outcome(heap, entry_depth)
            } else {
                while self.frames.len() > entry_depth {
                    let frame = self.frames.pop().unwrap();
                    self.regs.truncate(frame.base);
                }
                Err(err)
            }
        } else {
            self.run_loop_outcome(heap, entry_depth)
        };
        self.finish_async_gen_outcome(heap, gen_obj, promise_id, entry_depth, outcome)
    }

    fn finish_async_gen_outcome(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        entry_depth: usize,
        outcome: JsResult<FrameOutcome>,
    ) -> JsResult<()> {
        match outcome {
            Ok(FrameOutcome::Yielded(v)) => {
                Self::pop_async_gen_request(heap, gen_obj);
                Self::set_gen_pending_promise(heap, gen_obj, None);
                let iter_res = make_iter_result(heap, v, false);
                heap.resolve_promise(self, promise_id, iter_res)?;
            }
            Ok(FrameOutcome::Returned(v)) => {
                Self::pop_async_gen_request(heap, gen_obj);
                Self::mark_gen_completed(heap, gen_obj);
                let iter_res = make_iter_result(heap, v, true);
                heap.resolve_promise(self, promise_id, iter_res)?;
            }
            Ok(FrameOutcome::Awaited(v)) => {
                let awaited_p = heap.promise_resolve_value(self, v)?;
                heap.attach_promise_reaction(
                    awaited_p,
                    PromiseReaction::ResumeAsync {
                        gen_obj,
                        promise_id,
                    },
                );
            }
            Err(e) => {
                while self.frames.len() > entry_depth {
                    let frame = self.frames.pop().unwrap();
                    self.regs.truncate(frame.base);
                }
                Self::pop_async_gen_request(heap, gen_obj);
                Self::mark_gen_completed(heap, gen_obj);
                let ev = error_to_js_value(heap, e);
                heap.reject_promise(promise_id, ev);
            }
        }
        Ok(())
    }

    fn await_async_gen_return(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
    ) -> JsResult<()> {
        if let Some(ExoticObject::Generator(g)) = heap.get_object_mut(gen_obj).exotic_mut() {
            g.status = GeneratorStatus::SuspendedAwait;
            g.pending_promise = Some(promise_id);
        }
        let root_len = self.temp_roots.len();
        self.temp_roots.push(gen_obj);
        self.temp_roots.push(promise_id);
        let awaited_res = heap.promise_resolve_value(self, val);
        self.temp_roots.truncate(root_len);
        let awaited_p = awaited_res?;
        heap.attach_promise_reaction(
            awaited_p,
            PromiseReaction::AsyncGenReturn {
                gen_obj,
                promise_id,
            },
        );
        Ok(())
    }

    fn drain_async_gen_queue(&mut self, heap: &mut Heap, gen_obj: ObjId) -> JsResult<()> {
        loop {
            let (status, req) = match heap.get_object(gen_obj).exotic() {
                Some(ExoticObject::Generator(g)) if g.is_async && g.is_generator => {
                    (g.status, g.async_queue.front().copied())
                }
                _ => break,
            };
            let Some(req) = req else {
                break;
            };
            match status {
                GeneratorStatus::Executing | GeneratorStatus::SuspendedAwait => break,
                GeneratorStatus::Completed => match req.kind {
                    GeneratorResumeKind::Next => {
                        Self::pop_async_gen_request(heap, gen_obj);
                        let r = make_iter_result(heap, JsValue::UNDEFINED, true);
                        heap.fulfill_promise_direct(req.promise_id, r);
                    }
                    GeneratorResumeKind::Return => {
                        self.await_async_gen_return(heap, gen_obj, req.promise_id, req.val)?;
                    }
                    GeneratorResumeKind::Throw => {
                        Self::pop_async_gen_request(heap, gen_obj);
                        heap.reject_promise(req.promise_id, req.val);
                    }
                },
                GeneratorStatus::SuspendedStart => match req.kind {
                    GeneratorResumeKind::Return => {
                        Self::mark_gen_completed(heap, gen_obj);
                        self.await_async_gen_return(heap, gen_obj, req.promise_id, req.val)?;
                    }
                    GeneratorResumeKind::Throw => {
                        Self::pop_async_gen_request(heap, gen_obj);
                        Self::mark_gen_completed(heap, gen_obj);
                        heap.reject_promise(req.promise_id, req.val);
                    }
                    GeneratorResumeKind::Next => {
                        self.step_async_gen(heap, gen_obj, req.promise_id, req.val, false)?;
                    }
                },
                GeneratorStatus::SuspendedYield => {
                    if req.kind == GeneratorResumeKind::Return {
                        if self.find_return_handler(heap, gen_obj).is_some() {
                            if let Some(ExoticObject::Generator(g)) =
                                heap.get_object_mut(gen_obj).exotic_mut()
                            {
                                g.awaiting_return_resume = true;
                            }
                        } else {
                            Self::mark_gen_completed(heap, gen_obj);
                        }
                        self.await_async_gen_return(heap, gen_obj, req.promise_id, req.val)?;
                    } else {
                        let is_throw = req.kind == GeneratorResumeKind::Throw;
                        self.step_async_gen(heap, gen_obj, req.promise_id, req.val, is_throw)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_frame(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        args: &[JsValue],
        ret_dst: Option<usize>,
        construct_obj: Option<ObjId>,
    ) -> JsResult<()> {
        if self.frames.len() >= 10_000 {
            cold_path();
            return Err(JsError::range_error("Maximum call stack size exceeded"));
        }
        let proto = &self.prepared.module.functions[proto_id as usize];
        let base = self.regs.len();
        let num_regs = proto.num_regs as usize;
        self.regs.resize(base + num_regs, JsValue::UNDEFINED);

        let arity = proto.arity as usize;
        let copy_n = args.len().min(arity);
        if copy_n > 0 {
            self.regs[base..base + copy_n].copy_from_slice(&args[..copy_n]);
        }
        if proto.has_rest {
            let rest = if args.len() > arity {
                args[arity..].to_vec()
            } else {
                Vec::new()
            };
            let arr_id = heap.alloc_array(rest);
            self.regs[base + arity] = JsValue::from_arr_id(arr_id);
        }

        let module_exports = closure_id.and_then(|cid| heap.get_closure(cid).module_exports);
        let rare = if proto.num_local_cells > 0
            || proto.uses_arguments
            || construct_obj.is_some()
            || module_exports.is_some()
        {
            let mut local_cells = SmallVec::new();
            if proto.num_local_cells > 0 {
                for _ in 0..proto.num_local_cells {
                    local_cells.push(heap.alloc_upvalue(JsValue::UNDEFINED));
                }
                for &(param_reg, cell_slot) in &proto.captured_params {
                    let val = self.regs[base + param_reg as usize];
                    heap.set_upvalue(local_cells[cell_slot as usize], val);
                }
            }
            let arguments_obj = if proto.uses_arguments {
                Some(alloc_arguments_obj(heap, args))
            } else {
                None
            };
            let new_target = if construct_obj.is_some() {
                closure_id
                    .map(JsValue::from_func_id)
                    .unwrap_or(JsValue::UNDEFINED)
            } else {
                JsValue::UNDEFINED
            };
            Some(Box::new(FrameRareData {
                local_cells,
                construct_obj,
                new_target,
                arguments_obj,
                with_stack: Vec::new(),
                active_gen: None,
                module_exports,
            }))
        } else {
            None
        };

        self.frames.push(CallFrame {
            proto_id,
            closure_id,
            base,
            pc: 0,
            this_val,
            ret_dst,
            rare,
        });
        Ok(())
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn alloc_frame_rare_data(
        &self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        base: usize,
        caller_args_start: usize,
        argc: usize,
        construct_obj: Option<ObjId>,
        module_exports: Option<ObjId>,
    ) -> Box<FrameRareData> {
        let proto = &self.prepared.module.functions[proto_id as usize];
        let mut local_cells = SmallVec::new();
        if proto.num_local_cells > 0 {
            for _ in 0..proto.num_local_cells {
                local_cells.push(heap.alloc_upvalue(JsValue::UNDEFINED));
            }
            for &(param_reg, cell_slot) in &proto.captured_params {
                let val = self.regs[base + param_reg as usize];
                heap.set_upvalue(local_cells[cell_slot as usize], val);
            }
        }
        let arguments_obj = if proto.uses_arguments {
            let arg_slice: SmallVec<[JsValue; 8]> = self.regs
                [caller_args_start..caller_args_start + argc]
                .iter()
                .copied()
                .collect();
            Some(alloc_arguments_obj(heap, &arg_slice))
        } else {
            None
        };
        let new_target = if construct_obj.is_some() {
            closure_id
                .map(JsValue::from_func_id)
                .unwrap_or(JsValue::UNDEFINED)
        } else {
            JsValue::UNDEFINED
        };
        Box::new(FrameRareData {
            local_cells,
            construct_obj,
            new_target,
            arguments_obj,
            with_stack: Vec::new(),
            active_gen: None,
            module_exports,
        })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_frame_from_regs(
        &mut self,
        heap: &mut Heap,
        proto_id: u32,
        closure_id: Option<FuncId>,
        this_val: JsValue,
        caller_args_start: usize,
        argc: usize,
        ret_dst: Option<usize>,
        construct_obj: Option<ObjId>,
    ) -> JsResult<()> {
        if self.frames.len() >= 10_000 {
            cold_path();
            return Err(JsError::range_error("Maximum call stack size exceeded"));
        }
        let proto = &self.prepared.module.functions[proto_id as usize];
        let base = self.regs.len();
        let num_regs = proto.num_regs as usize;
        let arity = proto.arity as usize;
        let has_rest = proto.has_rest;
        let num_local_cells = proto.num_local_cells;
        let uses_arguments = proto.uses_arguments;

        self.regs.resize(base + num_regs, JsValue::UNDEFINED);

        let copy_n = argc.min(arity);
        if copy_n > 0 {
            self.regs
                .copy_within(caller_args_start..caller_args_start + copy_n, base);
        }
        if has_rest {
            cold_path();
            let rest = if argc > arity {
                self.regs[caller_args_start + arity..caller_args_start + argc].to_vec()
            } else {
                Vec::new()
            };
            let arr_id = heap.alloc_array(rest);
            self.regs[base + arity] = JsValue::from_arr_id(arr_id);
        }

        let module_exports = closure_id.and_then(|cid| heap.get_closure(cid).module_exports);
        let rare = if num_local_cells > 0
            || uses_arguments
            || construct_obj.is_some()
            || module_exports.is_some()
        {
            Some(self.alloc_frame_rare_data(
                heap,
                proto_id,
                closure_id,
                base,
                caller_args_start,
                argc,
                construct_obj,
                module_exports,
            ))
        } else {
            None
        };

        self.frames.push(CallFrame {
            proto_id,
            closure_id,
            base,
            pc: 0,
            this_val,
            ret_dst,
            rare,
        });
        Ok(())
    }

    #[inline(always)]
    fn finish_return(&mut self, mut ret_val: JsValue, min_depth: usize) -> Option<FrameOutcome> {
        let finished = self.frames.pop().unwrap();
        self.regs.truncate(finished.base);
        if let Some(inst) = finished.construct_obj()
            && !ret_val.is_object_like()
        {
            ret_val = JsValue::from_obj_id(inst);
        }
        if self.frames.len() <= min_depth {
            return Some(FrameOutcome::Returned(ret_val));
        }
        if let Some(dst_idx) = finished.ret_dst {
            self.regs[dst_idx] = ret_val;
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_call_method(
        &mut self,
        heap: &mut Heap,
        proto_id: usize,
        base: usize,
        dst: u16,
        obj: u16,
        key: u32,
        args_start: u16,
        argc: u16,
        ic: u32,
    ) -> JsResult<()> {
        let recv = self.regs[base + obj as usize];
        let method_res = if let Some(oid) = recv.as_obj_id() {
            let ic_idx = ic as usize;
            let mut ic_val = self.prepared.ics[proto_id][ic_idx];
            if let Some(val) = heap.get_object_prop_ic_fast(oid, &ic_val).or_else(|| {
                get_object_prop_proto_ic_fast(heap, oid, &self.prepared.ic_ext[proto_id][ic_idx])
            }) {
                Ok(val)
            } else {
                let key_id = self.prepared.str_ids[key as usize];
                let r = heap.get_property_ic_invoker(self, recv, key_id, &mut ic_val);
                self.prepared.ics[proto_id][ic_idx] = ic_val;
                if r.is_ok() {
                    try_populate_proto_read(
                        heap,
                        oid,
                        key_id,
                        &ic_val,
                        &mut self.prepared.ic_ext[proto_id][ic_idx],
                    );
                }
                r
            }
        } else {
            let key_id = self.prepared.str_ids[key as usize];
            heap.get_prop_key_invoker(self, recv, PropKey::Str(key_id))
        };
        let method_val = method_res?;
        self.dispatch_call_from_regs(
            heap,
            method_val,
            recv,
            base + args_start as usize,
            argc as usize,
            base + dst as usize,
            None,
        )
    }

    fn exec_construct(
        &mut self,
        heap: &mut Heap,
        base: usize,
        dst: u16,
        callee: u16,
        args_start: u16,
        argc: u16,
    ) -> JsResult<()> {
        let callee_val = self.regs[base + callee as usize];
        if let Some(fid) = callee_val.as_func_id() {
            let proto_obj = heap.closure_prototype(fid);
            let inst = heap.alloc_object_with_proto(Some(proto_obj));
            let (has_super, field_init) = {
                let cl = heap.get_closure(fid);
                (cl.super_ctor.is_some(), cl.field_init)
            };
            if !has_super && let Some(fi) = field_init {
                self.invoke(heap, fi, JsValue::from_obj_id(inst), &[])?;
            }
            self.dispatch_call_from_regs(
                heap,
                callee_val,
                JsValue::from_obj_id(inst),
                base + args_start as usize,
                argc as usize,
                base + dst as usize,
                Some(inst),
            )
        } else {
            self.exec_construct_slow(heap, base, dst, callee_val, args_start, argc)
        }
    }

    fn run_loop_outcome(&mut self, heap: &mut Heap, min_depth: usize) -> JsResult<FrameOutcome> {
        'frame: loop {
            let frame_idx = self.frames.len() - 1;
            let (proto_id, base, mut pc) = {
                let f = &self.frames[frame_idx];
                (f.proto_id as usize, f.base, f.pc)
            };

            let exit = {
                let prepared = &self.prepared;
                let frame = &self.frames[frame_idx];
                let code = prepared.packed_code[proto_id].as_slice();
                let ics = prepared.ics[proto_id].as_slice();
                let ic_ext = prepared.ic_ext[proto_id].as_slice();
                let regs = &mut self.regs[base..];

                loop {
                    let instr = code[pc];
                    pc += 1;

                    match instr.op() {
                        OP_NOP => {}
                        OP_LOAD_CONST => {
                            regs[instr.a() as usize] = prepared.consts[instr.d() as usize];
                        }
                        OP_LOAD_INT => {
                            regs[instr.a() as usize] = JsValue::from_i32(instr.d_i32());
                        }
                        OP_LOAD_UNDEF => {
                            regs[instr.a() as usize] = JsValue::UNDEFINED;
                        }
                        OP_LOAD_NULL => {
                            regs[instr.a() as usize] = JsValue::NULL;
                        }
                        OP_LOAD_TRUE => {
                            regs[instr.a() as usize] = JsValue::TRUE;
                        }
                        OP_LOAD_FALSE => {
                            regs[instr.a() as usize] = JsValue::FALSE;
                        }
                        OP_LOAD_THIS => {
                            regs[instr.a() as usize] = frame.this_val;
                        }
                        OP_MOVE => {
                            regs[instr.a() as usize] = regs[instr.b() as usize];
                        }
                        OP_GET_GLOBAL => {
                            let entry = prepared.global_cache[instr.d() as usize];
                            if entry.0 == heap.globals_version {
                                regs[instr.a() as usize] = entry.1;
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SET_GLOBAL => {
                            let key = prepared.str_ids[instr.d() as usize];
                            let val = regs[instr.a() as usize];
                            heap.set_global_by_id(key, val);
                        }
                        OP_GET_LOCAL_CELL => {
                            let uid = frame
                                .rare
                                .as_ref()
                                .expect("local cell without FrameRareData")
                                .local_cells[instr.d() as usize];
                            regs[instr.a() as usize] = heap.get_upvalue(uid);
                        }
                        OP_SET_LOCAL_CELL => {
                            let uid = frame
                                .rare
                                .as_ref()
                                .expect("local cell without FrameRareData")
                                .local_cells[instr.d() as usize];
                            let val = regs[instr.a() as usize];
                            heap.set_upvalue(uid, val);
                        }
                        OP_GET_UPVAL => {
                            let cid = frame.closure_id.expect("upvalue access inside closure");
                            let uid = heap.get_closure(cid).upvalues[instr.d() as usize];
                            regs[instr.a() as usize] = heap.get_upvalue(uid);
                        }
                        OP_SET_UPVAL => {
                            let cid = frame.closure_id.expect("upvalue write inside closure");
                            let uid = heap.get_closure(cid).upvalues[instr.d() as usize];
                            let val = regs[instr.a() as usize];
                            heap.set_upvalue(uid, val);
                        }
                        OP_ADD => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if a.is_i32() && b.is_i32() {
                                regs[instr.a() as usize] =
                                    match a.as_i32_unchecked().checked_add(b.as_i32_unchecked()) {
                                        Some(s) => JsValue::from_i32(s),
                                        None => JsValue::from_f64(
                                            (a.as_i32_unchecked() as f64)
                                                + (b.as_i32_unchecked() as f64),
                                        ),
                                    };
                            } else if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.add_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_ADD_INT_IMM => {
                            let a = regs[instr.b() as usize];
                            let imm = instr.d_i32();
                            if a.is_i32() {
                                regs[instr.a() as usize] =
                                    match a.as_i32_unchecked().checked_add(imm) {
                                        Some(s) => JsValue::from_i32(s),
                                        None => JsValue::from_f64(
                                            (a.as_i32_unchecked() as f64) + (imm as f64),
                                        ),
                                    };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SUB => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if a.is_i32() && b.is_i32() {
                                regs[instr.a() as usize] =
                                    match a.as_i32_unchecked().checked_sub(b.as_i32_unchecked()) {
                                        Some(d) => JsValue::from_i32(d),
                                        None => JsValue::from_f64(
                                            (a.as_i32_unchecked() as f64)
                                                - (b.as_i32_unchecked() as f64),
                                        ),
                                    };
                            } else if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.sub_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SUB_INT_IMM => {
                            let a = regs[instr.b() as usize];
                            let imm = instr.d_i32();
                            if a.is_i32() {
                                regs[instr.a() as usize] =
                                    match a.as_i32_unchecked().checked_sub(imm) {
                                        Some(d) => JsValue::from_i32(d),
                                        None => JsValue::from_f64(
                                            (a.as_i32_unchecked() as f64) - (imm as f64),
                                        ),
                                    };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_MUL => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.mul_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_DIV => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.div_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_REM => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if a.is_number() && b.is_number() {
                                regs[instr.a() as usize] = a.rem_numbers(b);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_NEG => {
                            let v = regs[instr.b() as usize];
                            if let Some(i) = v.as_i32() {
                                regs[instr.a() as usize] = if i == 0 {
                                    JsValue::from_f64(-0.0)
                                } else if let Some(neg) = i.checked_neg() {
                                    JsValue::from_i32(neg)
                                } else {
                                    JsValue::from_f64(-(i as f64))
                                };
                            } else if let Some(n) = v.as_number() {
                                regs[instr.a() as usize] = JsValue::from_f64(-n);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_NOT => {
                            let v = regs[instr.b() as usize];
                            if let Some(i) = v.as_i32() {
                                regs[instr.a() as usize] = JsValue::from_i32(!i);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_AND => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] = JsValue::from_i32(ia & ib);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_OR => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] = JsValue::from_i32(ia | ib);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_BIT_XOR => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] = JsValue::from_i32(ia ^ ib);
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SHL => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] =
                                    JsValue::from_i32(ia.wrapping_shl((ib as u32) & 0x1f));
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SHR => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                regs[instr.a() as usize] =
                                    JsValue::from_i32(ia.wrapping_shr((ib as u32) & 0x1f));
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_USHR => {
                            let a = regs[instr.b() as usize];
                            let b = regs[instr.c() as usize];
                            if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                                let r = (ia as u32).wrapping_shr((ib as u32) & 0x1f);
                                regs[instr.a() as usize] = if r <= i32::MAX as u32 {
                                    JsValue::from_i32(r as i32)
                                } else {
                                    JsValue::from_f64(r as f64)
                                };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_INC => {
                            let r = instr.a() as usize;
                            let v = regs[r];
                            if v.is_i32() {
                                regs[r] = match v.as_i32_unchecked().checked_add(1) {
                                    Some(n) => JsValue::from_i32(n),
                                    None => JsValue::from_f64((v.as_i32_unchecked() as f64) + 1.0),
                                };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_DEC => {
                            let r = instr.a() as usize;
                            let v = regs[r];
                            if v.is_i32() {
                                regs[r] = match v.as_i32_unchecked().checked_sub(1) {
                                    Some(n) => JsValue::from_i32(n),
                                    None => JsValue::from_f64((v.as_i32_unchecked() as f64) - 1.0),
                                };
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_NOT => {
                            let b = !heap.to_boolean(regs[instr.b() as usize]);
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_STRICT_EQ => {
                            let b =
                                heap.strict_eq(regs[instr.b() as usize], regs[instr.c() as usize]);
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_STRICT_NE => {
                            let b =
                                !heap.strict_eq(regs[instr.b() as usize], regs[instr.c() as usize]);
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_EQ => {
                            let b = heap
                                .abstract_eq(regs[instr.b() as usize], regs[instr.c() as usize]);
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_NE => {
                            let b = !heap
                                .abstract_eq(regs[instr.b() as usize], regs[instr.c() as usize]);
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_LT => {
                            let b = fast_less_than(
                                heap,
                                regs[instr.b() as usize],
                                regs[instr.c() as usize],
                            );
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_LE => {
                            let b = fast_less_eq(
                                heap,
                                regs[instr.b() as usize],
                                regs[instr.c() as usize],
                            );
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_GT => {
                            let b = fast_less_than(
                                heap,
                                regs[instr.c() as usize],
                                regs[instr.b() as usize],
                            );
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_GE => {
                            let b = fast_less_eq(
                                heap,
                                regs[instr.c() as usize],
                                regs[instr.b() as usize],
                            );
                            regs[instr.a() as usize] = JsValue::from_bool(b);
                        }
                        OP_JUMP_FWD => {
                            pc = instr.d() as usize;
                        }
                        OP_JUMP_BACK => {
                            pc = instr.d() as usize;
                            if heap.alloc_since_gc >= heap.gc_threshold {
                                cold_path();
                                break InnerExit::GcSafepoint;
                            }
                        }
                        OP_JUMP_IF_FALSE_FWD => {
                            if !heap.to_boolean(regs[instr.a() as usize]) {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_JUMP_IF_FALSE_BACK => {
                            if !heap.to_boolean(regs[instr.a() as usize]) {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_JUMP_IF_TRUE_FWD => {
                            if heap.to_boolean(regs[instr.a() as usize]) {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_JUMP_IF_TRUE_BACK => {
                            if heap.to_boolean(regs[instr.a() as usize]) {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_JUMP_IF_NULLISH_FWD => {
                            if regs[instr.a() as usize].is_nullish() {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_JUMP_IF_NULLISH_BACK => {
                            if regs[instr.a() as usize].is_nullish() {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_JUMP_IF_NOT_NULLISH_FWD => {
                            if !regs[instr.a() as usize].is_nullish() {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_JUMP_IF_NOT_NULLISH_BACK => {
                            if !regs[instr.a() as usize].is_nullish() {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_LT_JUMP_FALSE_FWD => {
                            if !fast_less_than(
                                heap,
                                regs[instr.a() as usize],
                                regs[instr.b() as usize],
                            ) {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_LT_JUMP_FALSE_BACK => {
                            if !fast_less_than(
                                heap,
                                regs[instr.a() as usize],
                                regs[instr.b() as usize],
                            ) {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_LE_JUMP_FALSE_FWD => {
                            if !fast_less_eq(
                                heap,
                                regs[instr.a() as usize],
                                regs[instr.b() as usize],
                            ) {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_LE_JUMP_FALSE_BACK => {
                            if !fast_less_eq(
                                heap,
                                regs[instr.a() as usize],
                                regs[instr.b() as usize],
                            ) {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_LT_INT_IMM_JUMP_FALSE_FWD => {
                            let a = regs[instr.a() as usize];
                            let imm = instr.bc_i16() as i32;
                            let cond = if a.is_i32() {
                                a.as_i32_unchecked() < imm
                            } else if a.is_number() {
                                a.as_number().unwrap() < imm as f64
                            } else {
                                less_than_slow(heap, a, JsValue::from_i32(imm))
                            };
                            if !cond {
                                pc = instr.d() as usize;
                            }
                        }
                        OP_LT_INT_IMM_JUMP_FALSE_BACK => {
                            let a = regs[instr.a() as usize];
                            let imm = instr.bc_i16() as i32;
                            let cond = if a.is_i32() {
                                a.as_i32_unchecked() < imm
                            } else if a.is_number() {
                                a.as_number().unwrap() < imm as f64
                            } else {
                                less_than_slow(heap, a, JsValue::from_i32(imm))
                            };
                            if !cond {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            }
                        }
                        OP_GT_JUMP_FALSE_FWD => {
                            if !fast_less_than(
                                heap,
                                regs[instr.b() as usize],
                                regs[instr.a() as usize],
                            ) {
                                pc = instr.d() as usize;
                            } else {
                                pc += 1;
                            }
                        }
                        OP_GT_JUMP_FALSE_BACK => {
                            if !fast_less_than(
                                heap,
                                regs[instr.b() as usize],
                                regs[instr.a() as usize],
                            ) {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            } else {
                                pc += 1;
                            }
                        }
                        OP_GT_INT_IMM_JUMP_FALSE_FWD => {
                            let a = regs[instr.a() as usize];
                            let imm = instr.bc_i16() as i32;
                            let cond = if a.is_i32() {
                                a.as_i32_unchecked() > imm
                            } else if a.is_number() {
                                a.as_number().unwrap() > imm as f64
                            } else {
                                less_than_slow(heap, JsValue::from_i32(imm), a)
                            };
                            if !cond {
                                pc = instr.d() as usize;
                            } else {
                                pc += 2;
                            }
                        }
                        OP_GT_INT_IMM_JUMP_FALSE_BACK => {
                            let a = regs[instr.a() as usize];
                            let imm = instr.bc_i16() as i32;
                            let cond = if a.is_i32() {
                                a.as_i32_unchecked() > imm
                            } else if a.is_number() {
                                a.as_number().unwrap() > imm as f64
                            } else {
                                less_than_slow(heap, JsValue::from_i32(imm), a)
                            };
                            if !cond {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            } else {
                                pc += 2;
                            }
                        }
                        OP_GE_JUMP_FALSE_FWD => {
                            if !fast_less_eq(
                                heap,
                                regs[instr.b() as usize],
                                regs[instr.a() as usize],
                            ) {
                                pc = instr.d() as usize;
                            } else {
                                pc += 1;
                            }
                        }
                        OP_GE_JUMP_FALSE_BACK => {
                            if !fast_less_eq(
                                heap,
                                regs[instr.b() as usize],
                                regs[instr.a() as usize],
                            ) {
                                pc = instr.d() as usize;
                                if heap.alloc_since_gc >= heap.gc_threshold {
                                    cold_path();
                                    break InnerExit::GcSafepoint;
                                }
                            } else {
                                pc += 1;
                            }
                        }
                        OP_NEW_OBJECT => {
                            let oid = heap.alloc_object_with_capacity(instr.d() as usize);
                            regs[instr.a() as usize] = JsValue::from_obj_id(oid);
                            if heap.alloc_since_gc >= heap.gc_threshold {
                                cold_path();
                                break InnerExit::GcSafepoint;
                            }
                        }
                        OP_NEW_ARRAY => {
                            let count = instr.d() as usize;
                            let elems = if count == 0 {
                                Vec::new()
                            } else {
                                let s = instr.b() as usize;
                                regs[s..s + count].to_vec()
                            };
                            let aid = heap.alloc_array(elems);
                            regs[instr.a() as usize] = JsValue::from_arr_id(aid);
                            if heap.alloc_since_gc >= heap.gc_threshold {
                                cold_path();
                                break InnerExit::GcSafepoint;
                            }
                        }
                        OP_ARRAY_PUSH => {
                            if let Some(aid) = regs[instr.a() as usize].as_arr_id() {
                                let v = regs[instr.b() as usize];
                                heap.get_array_mut(aid).elements.push(v);
                                heap.sync_array_view(aid);
                            }
                        }
                        OP_GET_PROP => {
                            let target = regs[instr.b() as usize];
                            if let Some(oid) = target.as_obj_id() {
                                let ic_idx = instr.d() as usize;
                                if let Some(val) =
                                    heap.get_object_prop_ic_fast(oid, &ics[ic_idx]).or_else(|| {
                                        get_object_prop_proto_ic_fast(heap, oid, &ic_ext[ic_idx])
                                    })
                                {
                                    regs[instr.a() as usize] = val;
                                } else {
                                    break InnerExit::Slow((pc - 1) as u32);
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_GET_LENGTH => {
                            let target = regs[instr.b() as usize];
                            if let Some(aid) = target.as_arr_id() {
                                regs[instr.a() as usize] =
                                    from_usize_len(heap.get_array(aid).elements.len());
                            } else if let Some(sid) = target.as_str_id() {
                                regs[instr.a() as usize] =
                                    from_usize_len(heap.get_string(sid).utf16_len());
                            } else if let Some(oid) = target.as_obj_id() {
                                let ic_idx = instr.d() as usize;
                                if let Some(val) =
                                    heap.get_object_prop_ic_fast(oid, &ics[ic_idx]).or_else(|| {
                                        get_object_prop_proto_ic_fast(heap, oid, &ic_ext[ic_idx])
                                    })
                                {
                                    regs[instr.a() as usize] = val;
                                } else {
                                    break InnerExit::Slow((pc - 1) as u32);
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SET_PROP => {
                            let target = regs[instr.a() as usize];
                            let v = regs[instr.b() as usize];
                            let ic_idx = instr.d() as usize;
                            if let Some(oid) = target.as_obj_id()
                                && (heap.set_object_prop_ic_fast(oid, v, &ics[ic_idx])
                                    || set_object_prop_transition_ic_fast(
                                        heap,
                                        oid,
                                        v,
                                        &ic_ext[ic_idx],
                                    ))
                            {
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_GET_ELEM => {
                            let target = regs[instr.b() as usize];
                            let k = regs[instr.c() as usize];
                            if let Some(aid) = target.as_arr_id()
                                && let Some(idx) = k.as_i32()
                                && idx >= 0
                                && let Some(&v) = heap.get_array(aid).elements.get(idx as usize)
                                && !v.is_empty()
                            {
                                regs[instr.a() as usize] = v;
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_SET_ELEM => {
                            let target = regs[instr.a() as usize];
                            let k = regs[instr.b() as usize];
                            let v = regs[instr.c() as usize];
                            if let Some(aid) = target.as_arr_id()
                                && let Some(idx) = k.as_i32()
                                && idx >= 0
                            {
                                let i = idx as usize;
                                let arr = heap.get_array_mut(aid);
                                if !arr.frozen {
                                    if i < arr.elements.len() {
                                        arr.elements[i] = v;
                                    } else {
                                        arr.elements.resize(i + 1, JsValue::UNDEFINED);
                                        arr.elements[i] = v;
                                        heap.sync_array_view(aid);
                                    }
                                }
                            } else {
                                break InnerExit::Slow((pc - 1) as u32);
                            }
                        }
                        OP_CALL_KNOWN => {
                            break InnerExit::CallKnown {
                                dst: instr.a(),
                                args_start: instr.b(),
                                argc: instr.c(),
                                proto_id: instr.d(),
                            };
                        }
                        OP_CALL => {
                            break InnerExit::Call {
                                dst: instr.a(),
                                callee: instr.b(),
                                args_start: instr.c(),
                                argc: instr.d(),
                            };
                        }
                        OP_CALL_PUSH_1 => {
                            if let Some(aid) = regs[instr.b() as usize].as_arr_id()
                                && let Some(len) =
                                    heap.array_push_one_fast(aid, regs[instr.c() as usize])
                            {
                                regs[instr.a() as usize] = from_usize_len(len);
                            } else {
                                break InnerExit::CallMethod((pc - 1) as u32);
                            }
                        }
                        OP_CALL_METHOD => {
                            break InnerExit::CallMethod(instr.d());
                        }
                        OP_CONSTRUCT => {
                            break InnerExit::Construct {
                                dst: instr.a(),
                                callee: instr.b(),
                                args_start: instr.c(),
                                argc: instr.d(),
                            };
                        }
                        OP_RETURN => {
                            break InnerExit::Return(regs[instr.a() as usize]);
                        }
                        OP_SLOW => {
                            break InnerExit::Slow(instr.d());
                        }
                        _ => {
                            cold_path();
                            break InnerExit::Orig((pc - 1) as u32);
                        }
                    }
                }
            };

            match exit {
                InnerExit::Return(ret_val) => {
                    if let Some(outcome) = self.finish_return(ret_val, min_depth) {
                        return Ok(outcome);
                    }
                }
                InnerExit::CallKnown {
                    dst,
                    args_start,
                    argc,
                    proto_id: target_proto,
                } => {
                    self.frames[frame_idx].pc = pc;
                    if let Err(err) = self.push_frame_from_regs(
                        heap,
                        target_proto,
                        None,
                        JsValue::UNDEFINED,
                        base + args_start as usize,
                        argc as usize,
                        Some(base + dst as usize),
                        None,
                    ) {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::Call {
                    dst,
                    callee,
                    args_start,
                    argc,
                } => {
                    self.frames[frame_idx].pc = pc;
                    let callee_val = self.regs[base + callee as usize];
                    if let Err(err) = self.dispatch_call_from_regs(
                        heap,
                        callee_val,
                        JsValue::UNDEFINED,
                        base + args_start as usize,
                        argc as usize,
                        base + dst as usize,
                        None,
                    ) {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::CallMethod(orig_pc) => {
                    self.frames[frame_idx].pc = pc;
                    let Instr::CallMethod {
                        dst,
                        obj,
                        key,
                        args_start,
                        argc,
                        ic,
                    } = self.prepared.module.functions[proto_id].code[orig_pc as usize]
                    else {
                        unreachable!("CallMethod exit must correspond to Instr::CallMethod");
                    };
                    if let Err(err) = self
                        .exec_call_method(heap, proto_id, base, dst, obj, key, args_start, argc, ic)
                    {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::Construct {
                    dst,
                    callee,
                    args_start,
                    argc,
                } => {
                    self.frames[frame_idx].pc = pc;
                    if let Err(err) = self.exec_construct(
                        heap,
                        base,
                        dst as u16,
                        callee as u16,
                        args_start as u16,
                        argc as u16,
                    ) {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::GcSafepoint => {
                    self.frames[frame_idx].pc = pc;
                    self.maybe_gc(heap);
                }
                InnerExit::Slow(orig_pc) => {
                    self.frames[frame_idx].pc = pc;
                    let instr = self.prepared.module.functions[proto_id].code[orig_pc as usize];
                    if let Err(err) = self.exec_slow_instr(heap, frame_idx, proto_id, base, instr) {
                        cold_path();
                        if !self.handle_exception(heap, &err, min_depth) {
                            return Err(err);
                        }
                    } else if heap.alloc_since_gc >= heap.gc_threshold {
                        cold_path();
                        self.maybe_gc(heap);
                    }
                }
                InnerExit::Orig(orig_pc) => {
                    cold_path();
                    self.frames[frame_idx].pc = pc;
                    let instr = self.prepared.module.functions[proto_id].code[orig_pc as usize];
                    match self.exec_orig_instr(heap, frame_idx, proto_id, base, min_depth, instr) {
                        Ok(Some(ret)) => return Ok(ret),
                        Ok(None) => {
                            if heap.alloc_since_gc >= heap.gc_threshold {
                                cold_path();
                                self.maybe_gc(heap);
                            }
                        }
                        Err(err) => {
                            cold_path();
                            if !self.handle_exception(heap, &err, min_depth) {
                                return Err(err);
                            }
                        }
                    }
                }
            }
            continue 'frame;
        }
    }

    /// Executes an original [`Instr`] escaped from the 8-byte packed stream
    /// (cold instructions and wide `>= 256`-register instructions).
    #[cold]
    #[inline(never)]
    fn exec_orig_instr(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        proto_id: usize,
        base: usize,
        min_depth: usize,
        instr: Instr,
    ) -> JsResult<Option<FrameOutcome>> {
        match instr {
            Instr::Nop => Ok(None),
            Instr::LoadConst { dst, idx } => {
                self.regs[base + dst as usize] = self.prepared.consts[idx as usize];
                Ok(None)
            }
            Instr::LoadInt { dst, imm } => {
                self.regs[base + dst as usize] = JsValue::from_i32(imm);
                Ok(None)
            }
            Instr::LoadUndef { dst } => {
                self.regs[base + dst as usize] = JsValue::UNDEFINED;
                Ok(None)
            }
            Instr::LoadNull { dst } => {
                self.regs[base + dst as usize] = JsValue::NULL;
                Ok(None)
            }
            Instr::LoadTrue { dst } => {
                self.regs[base + dst as usize] = JsValue::TRUE;
                Ok(None)
            }
            Instr::LoadFalse { dst } => {
                self.regs[base + dst as usize] = JsValue::FALSE;
                Ok(None)
            }
            Instr::LoadThis { dst } => {
                self.regs[base + dst as usize] = self.frames[frame_idx].this_val;
                Ok(None)
            }
            Instr::Move { dst, src } => {
                self.regs[base + dst as usize] = self.regs[base + src as usize];
                Ok(None)
            }
            Instr::SetGlobal { name, src } => {
                let key = self.prepared.str_ids[name as usize];
                let val = self.regs[base + src as usize];
                heap.set_global_by_id(key, val);
                Ok(None)
            }
            Instr::GetLocalCell { dst, slot } => {
                let uid = self.frames[frame_idx]
                    .rare
                    .as_ref()
                    .expect("local cell without FrameRareData")
                    .local_cells[slot as usize];
                self.regs[base + dst as usize] = heap.get_upvalue(uid);
                Ok(None)
            }
            Instr::SetLocalCell { slot, src } => {
                let uid = self.frames[frame_idx]
                    .rare
                    .as_ref()
                    .expect("local cell without FrameRareData")
                    .local_cells[slot as usize];
                let val = self.regs[base + src as usize];
                heap.set_upvalue(uid, val);
                Ok(None)
            }
            Instr::GetUpval { dst, idx } => {
                let cid = self.frames[frame_idx]
                    .closure_id
                    .expect("upvalue access inside closure");
                let uid = heap.get_closure(cid).upvalues[idx as usize];
                self.regs[base + dst as usize] = heap.get_upvalue(uid);
                Ok(None)
            }
            Instr::SetUpval { idx, src } => {
                let cid = self.frames[frame_idx]
                    .closure_id
                    .expect("upvalue write inside closure");
                let uid = heap.get_closure(cid).upvalues[idx as usize];
                let val = self.regs[base + src as usize];
                heap.set_upvalue(uid, val);
                Ok(None)
            }
            Instr::Not { dst, src } => {
                let b = !heap.to_boolean(self.regs[base + src as usize]);
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::StrictEq { dst, lhs, rhs } => {
                let b = heap.strict_eq(
                    self.regs[base + lhs as usize],
                    self.regs[base + rhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::StrictNe { dst, lhs, rhs } => {
                let b = !heap.strict_eq(
                    self.regs[base + lhs as usize],
                    self.regs[base + rhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Eq { dst, lhs, rhs } => {
                let b = heap.abstract_eq(
                    self.regs[base + lhs as usize],
                    self.regs[base + rhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Ne { dst, lhs, rhs } => {
                let b = !heap.abstract_eq(
                    self.regs[base + lhs as usize],
                    self.regs[base + rhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Lt { dst, lhs, rhs } => {
                let b = fast_less_than(
                    heap,
                    self.regs[base + lhs as usize],
                    self.regs[base + rhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Le { dst, lhs, rhs } => {
                let b = fast_less_eq(
                    heap,
                    self.regs[base + lhs as usize],
                    self.regs[base + rhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Gt { dst, lhs, rhs } => {
                let b = fast_less_than(
                    heap,
                    self.regs[base + rhs as usize],
                    self.regs[base + lhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Ge { dst, lhs, rhs } => {
                let b = fast_less_eq(
                    heap,
                    self.regs[base + rhs as usize],
                    self.regs[base + lhs as usize],
                );
                self.regs[base + dst as usize] = JsValue::from_bool(b);
                Ok(None)
            }
            Instr::Jump { target } => {
                self.frames[frame_idx].pc = target as usize;
                Ok(None)
            }
            Instr::JumpIfFalse { cond, target } => {
                if !heap.to_boolean(self.regs[base + cond as usize]) {
                    self.frames[frame_idx].pc = target as usize;
                }
                Ok(None)
            }
            Instr::JumpIfTrue { cond, target } => {
                if heap.to_boolean(self.regs[base + cond as usize]) {
                    self.frames[frame_idx].pc = target as usize;
                }
                Ok(None)
            }
            Instr::JumpIfNullish { val, target } => {
                if self.regs[base + val as usize].is_nullish() {
                    self.frames[frame_idx].pc = target as usize;
                }
                Ok(None)
            }
            Instr::JumpIfNotNullish { val, target } => {
                if !self.regs[base + val as usize].is_nullish() {
                    self.frames[frame_idx].pc = target as usize;
                }
                Ok(None)
            }
            Instr::LtJumpFalse { lhs, rhs, target } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                if !fast_less_than(heap, a, b) {
                    self.frames[frame_idx].pc = target as usize;
                }
                Ok(None)
            }
            Instr::LeJumpFalse { lhs, rhs, target } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                if !fast_less_eq(heap, a, b) {
                    self.frames[frame_idx].pc = target as usize;
                }
                Ok(None)
            }
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                let a = self.regs[base + lhs as usize];
                if !fast_less_than(heap, a, JsValue::from_i32(imm as i32)) {
                    self.frames[frame_idx].pc = target as usize;
                }
                Ok(None)
            }
            Instr::NewObject { dst, cap } => {
                let oid = heap.alloc_object_with_capacity(cap as usize);
                self.regs[base + dst as usize] = JsValue::from_obj_id(oid);
                Ok(None)
            }
            Instr::NewArray { dst, start, count } => {
                let s = base + start as usize;
                let elems = if count == 0 {
                    Vec::new()
                } else {
                    self.regs[s..s + count as usize].to_vec()
                };
                let aid = heap.alloc_array(elems);
                self.regs[base + dst as usize] = JsValue::from_arr_id(aid);
                Ok(None)
            }
            Instr::ArrayPush { arr, val } => {
                if let Some(aid) = self.regs[base + arr as usize].as_arr_id() {
                    let v = self.regs[base + val as usize];
                    heap.get_array_mut(aid).elements.push(v);
                    heap.sync_array_view(aid);
                }
                Ok(None)
            }
            Instr::CallKnown {
                dst,
                proto_id: target_proto,
                args_start,
                argc,
            } => self
                .push_frame_from_regs(
                    heap,
                    target_proto,
                    None,
                    JsValue::UNDEFINED,
                    base + args_start as usize,
                    argc as usize,
                    Some(base + dst as usize),
                    None,
                )
                .map(|()| None),
            Instr::Call {
                dst,
                callee,
                args_start,
                argc,
            } => {
                let callee_val = self.regs[base + callee as usize];
                self.dispatch_call_from_regs(
                    heap,
                    callee_val,
                    JsValue::UNDEFINED,
                    base + args_start as usize,
                    argc as usize,
                    base + dst as usize,
                    None,
                )
                .map(|()| None)
            }
            Instr::CallMethod {
                dst,
                obj,
                key,
                args_start,
                argc,
                ic,
            } => self
                .exec_call_method(heap, proto_id, base, dst, obj, key, args_start, argc, ic)
                .map(|()| None),
            Instr::Construct {
                dst,
                callee,
                args_start,
                argc,
            } => self
                .exec_construct(heap, base, dst, callee, args_start, argc)
                .map(|()| None),
            Instr::Return { val } => {
                let ret_val = self.regs[base + val as usize];
                Ok(self.finish_return(ret_val, min_depth))
            }
            Instr::GetGlobal { .. }
            | Instr::GetGlobalOrUndef { .. }
            | Instr::Add { .. }
            | Instr::AddIntImm { .. }
            | Instr::Sub { .. }
            | Instr::SubIntImm { .. }
            | Instr::Mul { .. }
            | Instr::Div { .. }
            | Instr::Rem { .. }
            | Instr::Neg { .. }
            | Instr::BitNot { .. }
            | Instr::BitAnd { .. }
            | Instr::BitOr { .. }
            | Instr::BitXor { .. }
            | Instr::Shl { .. }
            | Instr::Shr { .. }
            | Instr::Ushr { .. }
            | Instr::Inc { .. }
            | Instr::Dec { .. }
            | Instr::ToNumber { .. }
            | Instr::ToString { .. }
            | Instr::GetProp { .. }
            | Instr::SetProp { .. }
            | Instr::GetElem { .. }
            | Instr::SetElem { .. }
            | Instr::DefineOwnProp { .. }
            | Instr::MakeClosure { .. }
            | Instr::CallWithThis { .. } => self
                .exec_slow_instr(heap, frame_idx, proto_id, base, instr)
                .map(|()| None),
            _ => self.exec_cold_instr(heap, frame_idx, proto_id, base, instr),
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_construct_slow(
        &mut self,
        heap: &mut Heap,
        base: usize,
        dst: u16,
        callee_val: JsValue,
        args_start: u16,
        argc: u16,
    ) -> JsResult<()> {
        if let Some(oid) = callee_val.as_obj_id()
            && heap.is_proxy_obj(oid)
        {
            let args: SmallVec<[JsValue; 8]> = self.regs
                [base + args_start as usize..base + args_start as usize + argc as usize]
                .iter()
                .copied()
                .collect();
            heap.proxy_construct(self, oid, &args, callee_val).map(|v| {
                self.regs[base + dst as usize] = v;
            })
        } else if let Some(oid) = callee_val.as_obj_id()
            && matches!(
                heap.get_object(oid).exotic(),
                Some(ExoticObject::BoundFunction(_))
            )
        {
            let call_args: SmallVec<[JsValue; 8]> = self.regs
                [base + args_start as usize..base + args_start as usize + argc as usize]
                .iter()
                .copied()
                .collect();
            self.construct_value(heap, callee_val, &call_args).map(|v| {
                self.regs[base + dst as usize] = v;
            })
        } else if let Some(oid) = callee_val.as_obj_id()
            && {
                let no_ctor = heap.intern("__no_construct__");
                heap.get_object_prop(oid, no_ctor).as_bool() == Some(true)
            }
        {
            Err(JsError::type_error("Target is not a constructor"))
        } else if let Some(oid) = callee_val.as_obj_id()
            && let Some(nid) = heap
                .get_object_prop(oid, self.prepared.construct_key)
                .as_native_fn_id()
        {
            self.dispatch_call_from_regs(
                heap,
                JsValue::from_native_fn_id(nid),
                JsValue::UNDEFINED,
                base + args_start as usize,
                argc as usize,
                base + dst as usize,
                None,
            )
        } else {
            // Built-in constructors like `new Array(n)`, `new Map()`, `new Set()`, `new Error(msg)`
            self.dispatch_call_from_regs(
                heap,
                callee_val,
                JsValue::UNDEFINED,
                base + args_start as usize,
                argc as usize,
                base + dst as usize,
                None,
            )
        }
    }

    #[inline(never)]
    fn exec_slow_instr(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        proto_id: usize,
        base: usize,
        instr: Instr,
    ) -> JsResult<()> {
        match instr {
            Instr::GetGlobal { dst, name } => {
                let idx = name as usize;
                let ver = heap.globals_version;
                let key = self.prepared.str_ids[idx];
                match heap.get_global(key) {
                    Some(v) => {
                        self.prepared.global_cache[idx] = (ver, v);
                        self.regs[base + dst as usize] = v;
                        Ok(())
                    }
                    None => {
                        cold_path();
                        Err(JsError::reference_error(format!(
                            "{} is not defined",
                            heap.get_str(key)
                        )))
                    }
                }
            }
            Instr::GetGlobalOrUndef { dst, name } => {
                let idx = name as usize;
                let ver = heap.globals_version;
                let key = self.prepared.str_ids[idx];
                let val = match heap.get_global(key) {
                    Some(v) => {
                        self.prepared.global_cache[idx] = (ver, v);
                        v
                    }
                    None => JsValue::UNDEFINED,
                };
                self.regs[base + dst as usize] = val;
                Ok(())
            }
            Instr::Add { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.add_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::AddIntImm { dst, lhs, imm } => {
                let a = self.regs[base + lhs as usize];
                let v = heap.add_checked(self, a, JsValue::from_i32(imm as i32))?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Sub { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.sub_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::SubIntImm { dst, lhs, imm } => {
                let a = self.regs[base + lhs as usize];
                let v = heap.sub_checked(self, a, JsValue::from_i32(imm as i32))?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Mul { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.mul_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Div { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.div_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Rem { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let v = heap.rem_checked(self, a, b)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::Neg { dst, src } => {
                let v = self.regs[base + src as usize];
                let res = heap.neg_checked(self, v)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::BitNot { dst, src } => {
                let v = self.regs[base + src as usize];
                let res = heap.bit_not_checked(self, v)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::BitAnd { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 0, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::BitOr { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 1, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::BitXor { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 2, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::Shl { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 3, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::Shr { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 4, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::Ushr { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                let res = heap.bit_op_checked(self, 5, a, b)?;
                self.regs[base + dst as usize] = res;
                Ok(())
            }
            Instr::Inc { reg } => {
                let v = self.regs[base + reg as usize];
                if let Some(bid) = v.as_bigint_id() {
                    let next = heap.get_bigint(bid) + 1;
                    self.regs[base + reg as usize] =
                        JsValue::from_bigint_id(heap.alloc_bigint(next));
                    Ok(())
                } else {
                    let n = heap.to_number_checked(self, v)?;
                    self.regs[base + reg as usize] = JsValue::from_f64(n + 1.0);
                    Ok(())
                }
            }
            Instr::Dec { reg } => {
                let v = self.regs[base + reg as usize];
                if let Some(bid) = v.as_bigint_id() {
                    let next = heap.get_bigint(bid) - 1;
                    self.regs[base + reg as usize] =
                        JsValue::from_bigint_id(heap.alloc_bigint(next));
                    Ok(())
                } else {
                    let n = heap.to_number_checked(self, v)?;
                    self.regs[base + reg as usize] = JsValue::from_f64(n - 1.0);
                    Ok(())
                }
            }
            Instr::ToNumber { dst, src } => {
                let v = self.regs[base + src as usize];
                let n = heap.to_number_checked(self, v)?;
                self.regs[base + dst as usize] = JsValue::from_number(n);
                Ok(())
            }
            Instr::ToString { dst, src } => {
                let v = self.regs[base + src as usize];
                let sid = heap.to_string_checked(self, v)?;
                self.regs[base + dst as usize] = JsValue::from_str_id(sid);
                Ok(())
            }
            Instr::GetProp { dst, obj, key, ic } => {
                let target = self.regs[base + obj as usize];
                let key_id = self.prepared.str_ids[key as usize];
                if let Some(oid) = target.as_obj_id() {
                    let ic_idx = ic as usize;
                    let mut ic_val = self.prepared.ics[proto_id][ic_idx];
                    let res = heap.get_property_ic_invoker(self, target, key_id, &mut ic_val);
                    self.prepared.ics[proto_id][ic_idx] = ic_val;
                    if res.is_ok() {
                        try_populate_proto_read(
                            heap,
                            oid,
                            key_id,
                            &ic_val,
                            &mut self.prepared.ic_ext[proto_id][ic_idx],
                        );
                    }
                    let v = res?;
                    self.regs[base + dst as usize] = v;
                    Ok(())
                } else {
                    let v = heap.get_prop_key_invoker(self, target, PropKey::Str(key_id))?;
                    self.regs[base + dst as usize] = v;
                    Ok(())
                }
            }
            Instr::SetProp { obj, key, val, ic } => {
                let target = self.regs[base + obj as usize];
                let v = self.regs[base + val as usize];
                let ic_idx = ic as usize;
                let mut ic_val = self.prepared.ics[proto_id][ic_idx];
                let key_id = self.prepared.str_ids[key as usize];
                let pre_state = target.as_obj_id().and_then(|oid| {
                    let obj = heap.get_object(oid);
                    obj.is_fast_shape().then_some((oid, obj.shape_id))
                });
                let res = heap.set_property_ic_invoker(self, target, key_id, v, &mut ic_val);
                self.prepared.ics[proto_id][ic_idx] = ic_val;
                if res.is_ok()
                    && let Some((oid, from_shape)) = pre_state
                {
                    try_populate_transition_store(
                        heap,
                        oid,
                        from_shape,
                        key_id,
                        &mut self.prepared.ic_ext[proto_id][ic_idx],
                    );
                }
                res
            }
            Instr::GetElem { dst, obj, key } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                let v = heap.get_element_invoker(self, target, k)?;
                self.regs[base + dst as usize] = v;
                Ok(())
            }
            Instr::SetElem { obj, key, val } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                let v = self.regs[base + val as usize];
                heap.set_element_invoker(self, target, k, v)
            }
            Instr::DefineOwnProp { obj, key, val } => {
                let target = self.regs[base + obj as usize];
                let v = self.regs[base + val as usize];
                let key_id = self.prepared.str_ids[key as usize];
                heap.create_data_property_str(self, target, key_id, v)
            }
            Instr::MakeClosure {
                dst,
                proto_id: child_id,
            } => {
                let child = &self.prepared.module.functions[child_id as usize];
                let mut upvalues = SmallVec::with_capacity(child.upvalues.len());
                for uv in &child.upvalues {
                    let uid = if uv.is_local {
                        self.frames[frame_idx]
                            .rare
                            .as_ref()
                            .expect("local cell without FrameRareData")
                            .local_cells[uv.index as usize]
                    } else {
                        let cur_cl = self.frames[frame_idx]
                            .closure_id
                            .expect("forwarding upvalue inside closure");
                        heap.get_closure(cur_cl).upvalues[uv.index as usize]
                    };
                    upvalues.push(uid);
                }
                let bound_this = if child.is_arrow {
                    Some(self.frames[frame_idx].this_val)
                } else {
                    None
                };
                let module_exports = self.frames[frame_idx].module_exports();
                let fid = heap.alloc_closure(JsClosure {
                    proto_id: child_id,
                    upvalues,
                    name: self.prepared.str_ids[child.name_str as usize],
                    arity: child.arity,
                    prototype: None,
                    bound_this,
                    is_arrow: child.is_arrow,
                    extra_props: None,
                    home_object: None,
                    super_ctor: None,
                    field_init: None,
                    module_exports,
                });
                self.regs[base + dst as usize] = JsValue::from_func_id(fid);
                Ok(())
            }
            Instr::CallWithThis {
                dst,
                callee,
                this_reg,
                args_start,
                argc,
            } => {
                let callee_val = self.regs[base + callee as usize];
                let recv = self.regs[base + this_reg as usize];
                self.dispatch_call_from_regs(
                    heap,
                    callee_val,
                    recv,
                    base + args_start as usize,
                    argc as usize,
                    base + dst as usize,
                    None,
                )
            }
            _ => unreachable!("unexpected instruction routed to exec_slow_instr: {instr:?}"),
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_cold_instr(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        _proto_id: usize,
        base: usize,
        instr: Instr,
    ) -> JsResult<Option<FrameOutcome>> {
        match instr {
            Instr::ReboxLocalCell { slot } => {
                let cells = &mut self.frames[frame_idx].rare_mut().local_cells;
                let old_uid = cells[slot as usize];
                let val = heap.get_upvalue(old_uid);
                let new_uid = heap.alloc_upvalue(val);
                cells[slot as usize] = new_uid;
                Ok(None)
            }
            Instr::LoadNewTarget { dst } => {
                self.regs[base + dst as usize] = self.frames[frame_idx].new_target();
                Ok(None)
            }
            Instr::LoadArguments { dst } => {
                let obj = match self.frames[frame_idx]
                    .rare
                    .as_ref()
                    .and_then(|r| r.arguments_obj)
                {
                    Some(id) => id,
                    None => {
                        let id = alloc_arguments_obj(heap, &[]);
                        self.frames[frame_idx].rare_mut().arguments_obj = Some(id);
                        id
                    }
                };
                self.regs[base + dst as usize] = JsValue::from_obj_id(obj);
                Ok(None)
            }
            Instr::Pow { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                heap.pow_checked(self, a, b).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::TypeOf { dst, src } => {
                let v = self.regs[base + src as usize];
                let tag = if heap.is_callable_val(v) {
                    "function"
                } else {
                    v.typeof_str()
                };
                let sid = heap.intern(tag);
                self.regs[base + dst as usize] = JsValue::from_str_id(sid);
                Ok(None)
            }
            Instr::In { dst, lhs, rhs } => {
                let target = self.regs[base + rhs as usize];
                let key = self.regs[base + lhs as usize];
                heap.has_property_invoker(self, target, key).map(|res| {
                    self.regs[base + dst as usize] = JsValue::from_bool(res);
                    None
                })
            }
            Instr::InstanceOf { dst, lhs, rhs } => {
                let a = self.regs[base + lhs as usize];
                let b = self.regs[base + rhs as usize];
                heap.instance_of_invoker(self, a, b).map(|res| {
                    self.regs[base + dst as usize] = JsValue::from_bool(res);
                    None
                })
            }
            Instr::ArraySpread { arr, src } => {
                let src_val = self.regs[base + src as usize];
                if let Some(dst_aid) = self.regs[base + arr as usize].as_arr_id() {
                    match heap.collect_iterable(self, src_val) {
                        Ok(items) => {
                            heap.get_array_mut(dst_aid)
                                .elements
                                .extend_from_slice(&items);
                            heap.sync_array_view(dst_aid);
                            Ok(None)
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    Ok(None)
                }
            }
            Instr::ObjectSpread { obj, src } => {
                if let Some(dst_oid) = self.regs[base + obj as usize].as_obj_id() {
                    let src_val = self.regs[base + src as usize];
                    heap.copy_data_properties(self, dst_oid, src_val)
                        .map(|()| None)
                } else {
                    Ok(None)
                }
            }
            Instr::DefineDataProp { obj, key, val } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                let v = self.regs[base + val as usize];
                heap.to_prop_key_invoker(self, k)
                    .and_then(|pkey| heap.create_data_property(self, target, pkey, v))
                    .map(|()| None)
            }
            Instr::ToPropKey { dst, src } => {
                let v = self.regs[base + src as usize];
                heap.to_prop_key_invoker(self, v).map(|pkey| {
                    let out = match pkey {
                        sje_runtime::PropKey::Str(s) => JsValue::from_str_id(s),
                        sje_runtime::PropKey::Sym(s) => JsValue::from_sym_id(s),
                    };
                    self.regs[base + dst as usize] = out;
                    None
                })
            }
            Instr::DeleteElem { dst, obj, key } => {
                let target = self.regs[base + obj as usize];
                let k = self.regs[base + key as usize];
                heap.delete_element_invoker(self, target, k).map(|ok| {
                    self.regs[base + dst as usize] = JsValue::from_bool(ok);
                    None
                })
            }
            Instr::ObjectKeys { dst, obj } => {
                let target = self.regs[base + obj as usize];
                let keys: Vec<JsValue> = if let Some(oid) = target.as_obj_id() {
                    heap.object_own_keys_mut(oid)
                        .into_iter()
                        .map(JsValue::from_str_id)
                        .collect()
                } else if let Some(aid) = target.as_arr_id() {
                    let len = heap.get_array(aid).elements.len();
                    (0..len)
                        .map(|i| JsValue::from_str_id(heap.alloc_string(i.to_string())))
                        .collect()
                } else {
                    Vec::new()
                };
                let aid = heap.alloc_array(keys);
                self.regs[base + dst as usize] = JsValue::from_arr_id(aid);
                Ok(None)
            }
            Instr::SetProto { obj, proto } => {
                if let (Some(oid), Some(pid)) = (
                    self.regs[base + obj as usize].as_obj_id(),
                    self.regs[base + proto as usize].as_obj_id(),
                ) {
                    heap.get_object_mut(oid).prototype = Some(pid);
                }
                Ok(None)
            }
            Instr::DefineAccessor {
                obj,
                key,
                func,
                is_setter,
            } => {
                if let Some(oid) = self.regs[base + obj as usize].as_obj_id() {
                    let k_val = self.regs[base + key as usize];
                    let fn_val = self.regs[base + func as usize];
                    let pkey = heap.to_prop_key(k_val);
                    heap.object_define_accessor(oid, pkey, fn_val, is_setter);
                }
                Ok(None)
            }
            Instr::FreezeObject { obj } => {
                let v = self.regs[base + obj as usize];
                if let Some(oid) = v.as_obj_id() {
                    heap.object_freeze(oid);
                } else if let Some(aid) = v.as_arr_id() {
                    heap.array_freeze(aid);
                }
                Ok(None)
            }
            Instr::GetTemplateObject { dst, site_id } => {
                let cached = self.prepared.template_cache[site_id as usize];
                if cached != JsValue::EMPTY {
                    self.regs[base + dst as usize] = cached;
                    Ok(None)
                } else {
                    let (cooked_ids, raw_ids) =
                        &self.prepared.module.template_sites[site_id as usize];
                    let cooked_elems: Vec<JsValue> = cooked_ids
                        .iter()
                        .map(|&idx| JsValue::from_str_id(self.prepared.str_ids[idx as usize]))
                        .collect();
                    let raw_elems: Vec<JsValue> = raw_ids
                        .iter()
                        .map(|&idx| JsValue::from_str_id(self.prepared.str_ids[idx as usize]))
                        .collect();
                    let raw_aid = heap.alloc_array(raw_elems);
                    let raw_val = JsValue::from_arr_id(raw_aid);
                    let cooked_aid = heap.alloc_array(cooked_elems);
                    let cooked_val = JsValue::from_arr_id(cooked_aid);
                    let raw_key = heap.intern("raw");
                    let extra = heap.alloc_object();
                    heap.get_array_mut(cooked_aid).extra_props = Some(extra);
                    heap.object_define_own_property(
                        extra,
                        PropKey::Str(raw_key),
                        Some(raw_val),
                        Some(false),
                        None,
                        None,
                        Some(false),
                        Some(false),
                    )?;
                    heap.array_freeze(raw_aid);
                    heap.array_freeze(cooked_aid);
                    self.prepared.template_cache[site_id as usize] = cooked_val;
                    self.regs[base + dst as usize] = cooked_val;
                    Ok(None)
                }
            }
            Instr::SetHomeObject { func, home } => {
                if let Some(fid) = self.regs[base + func as usize].as_func_id() {
                    heap.get_closure_mut(fid).home_object = Some(self.regs[base + home as usize]);
                }
                Ok(None)
            }
            Instr::SetSuperCtor { func, super_ctor } => {
                if let Some(fid) = self.regs[base + func as usize].as_func_id() {
                    let sc = self.regs[base + super_ctor as usize];
                    heap.get_closure_mut(fid).super_ctor = Some(sc);
                }
                Ok(None)
            }
            Instr::SetFieldInit { func, init_fn } => {
                if let Some(fid) = self.regs[base + func as usize].as_func_id() {
                    let fi = self.regs[base + init_fn as usize];
                    heap.get_closure_mut(fid).field_init = Some(fi);
                }
                Ok(None)
            }
            Instr::SuperCall {
                dst,
                args_start,
                argc,
            } => self
                .eval_super_call(heap, frame_idx, base, args_start, argc)
                .map(|val| {
                    self.regs[base + dst as usize] = val;
                    None
                }),
            Instr::GetSuperProp { dst, key } => {
                let key_id = self.prepared.str_ids[key as usize];
                self.eval_super_get(heap, frame_idx, PropKey::Str(key_id))
                    .map(|v| {
                        self.regs[base + dst as usize] = v;
                        None
                    })
            }
            Instr::GetSuperElem { dst, key } => {
                let k_val = self.regs[base + key as usize];
                let pkey = heap.to_prop_key(k_val);
                self.eval_super_get(heap, frame_idx, pkey).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::AllocPrivateBrand { dst } => {
                let brand = heap.alloc_private_brand();
                self.regs[base + dst as usize] = JsValue::from_i32(brand as i32);
                Ok(None)
            }
            Instr::DefinePrivate {
                obj,
                brand,
                slot_id,
                val,
                kind,
            } => {
                let target = self.regs[base + obj as usize];
                let v = self.regs[base + val as usize];
                let brand_id = self.regs[base + brand as usize].as_i32().unwrap_or(0) as u32;
                let key = ((brand_id as u64) << 32) | (slot_id as u64);
                let res = match kind {
                    0 => heap.define_private_slot(target, key, PrivateSlot::Data(v)),
                    1 => heap.define_private_slot(target, key, PrivateSlot::Method(v)),
                    2 => heap.define_private_accessor(target, key, v, false),
                    _ => heap.define_private_accessor(target, key, v, true),
                };
                res.map(|()| None)
            }
            Instr::GetPrivate {
                dst,
                obj,
                brand,
                slot_id,
            } => {
                let target = self.regs[base + obj as usize];
                let brand_id = self.regs[base + brand as usize].as_i32().unwrap_or(0) as u32;
                let key = ((brand_id as u64) << 32) | (slot_id as u64);
                heap.get_private_slot(self, target, key).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::SetPrivate {
                obj,
                brand,
                slot_id,
                val,
            } => {
                let target = self.regs[base + obj as usize];
                let v = self.regs[base + val as usize];
                let brand_id = self.regs[base + brand as usize].as_i32().unwrap_or(0) as u32;
                let key = ((brand_id as u64) << 32) | (slot_id as u64);
                heap.set_private_slot(self, target, key, v).map(|()| None)
            }
            Instr::HasPrivate {
                dst,
                obj,
                brand,
                slot_id,
            } => {
                let target = self.regs[base + obj as usize];
                let brand_id = self.regs[base + brand as usize].as_i32().unwrap_or(0) as u32;
                let key = ((brand_id as u64) << 32) | (slot_id as u64);
                heap.has_private_slot(target, key).map(|b| {
                    self.regs[base + dst as usize] = JsValue::from_bool(b);
                    None
                })
            }
            Instr::PushWith { obj } => {
                let v = self.regs[base + obj as usize];
                if v.is_nullish() {
                    Err(JsError::type_error(
                        "Cannot convert undefined or null to object",
                    ))
                } else if let Some(oid) = v.as_obj_id() {
                    self.frames[frame_idx].rare_mut().with_stack.push(oid);
                    Ok(None)
                } else {
                    let empty = heap.alloc_object();
                    self.frames[frame_idx].rare_mut().with_stack.push(empty);
                    Ok(None)
                }
            }
            Instr::PopWith => {
                if let Some(rare) = &mut self.frames[frame_idx].rare {
                    rare.with_stack.pop();
                }
                Ok(None)
            }
            Instr::GetWithVar {
                dst,
                name,
                limit,
                has_lexical,
            } => {
                let key_id = self.prepared.str_ids[name as usize];
                let with_objs: SmallVec<[ObjId; 4]> = self.frames[frame_idx]
                    .rare
                    .as_ref()
                    .map(|r| {
                        r.with_stack
                            .iter()
                            .rev()
                            .take(limit as usize)
                            .copied()
                            .collect()
                    })
                    .unwrap_or_default();
                let mut found_oid = None;
                let unscopables_sym = heap.well_known_symbols.unscopables;
                for oid in with_objs {
                    if heap.has_object_prop(oid, key_id) {
                        let unscopables = heap.get_object_symbol_prop(oid, unscopables_sym);
                        let blocked = if unscopables.is_object_like() {
                            heap.get_prop_key_invoker(self, unscopables, PropKey::Str(key_id))
                                .is_ok_and(|u| heap.to_boolean(u))
                        } else {
                            false
                        };
                        if !blocked {
                            found_oid = Some(oid);
                            break;
                        }
                    }
                }
                if let Some(oid) = found_oid {
                    heap.get_prop_key_invoker(self, JsValue::from_obj_id(oid), PropKey::Str(key_id))
                        .map(|v| {
                            self.regs[base + dst as usize] = v;
                            None
                        })
                } else if has_lexical {
                    Ok(None)
                } else {
                    match heap.get_global(key_id) {
                        Some(v) => {
                            self.regs[base + dst as usize] = v;
                            Ok(None)
                        }
                        None => Err(JsError::reference_error(format!(
                            "{} is not defined",
                            heap.get_str(key_id)
                        ))),
                    }
                }
            }
            Instr::SetWithVar {
                handled,
                name,
                src,
                limit,
            } => {
                let key_id = self.prepared.str_ids[name as usize];
                let val = self.regs[base + src as usize];
                let with_objs: SmallVec<[ObjId; 4]> = self.frames[frame_idx]
                    .rare
                    .as_ref()
                    .map(|r| {
                        r.with_stack
                            .iter()
                            .rev()
                            .take(limit as usize)
                            .copied()
                            .collect()
                    })
                    .unwrap_or_default();
                let mut found_oid = None;
                let unscopables_sym = heap.well_known_symbols.unscopables;
                for oid in with_objs {
                    if heap.has_object_prop(oid, key_id) {
                        let unscopables = heap.get_object_symbol_prop(oid, unscopables_sym);
                        let blocked = if unscopables.is_object_like() {
                            heap.get_prop_key_invoker(self, unscopables, PropKey::Str(key_id))
                                .is_ok_and(|u| heap.to_boolean(u))
                        } else {
                            false
                        };
                        if !blocked {
                            found_oid = Some(oid);
                            break;
                        }
                    }
                }
                if let Some(oid) = found_oid {
                    heap.set_prop_key_invoker(
                        self,
                        JsValue::from_obj_id(oid),
                        PropKey::Str(key_id),
                        val,
                    )
                    .map(|()| {
                        self.regs[base + handled as usize] = JsValue::TRUE;
                        None
                    })
                } else {
                    self.regs[base + handled as usize] = JsValue::FALSE;
                    Ok(None)
                }
            }
            Instr::Dispose { reg, is_async } => {
                let res_val = self.regs[base + reg as usize];
                heap.dispose_resource(self, res_val, is_async)
                    .map(|()| None)
            }
            Instr::MakeSuppressedError {
                dst,
                error,
                suppressed,
            } => {
                let err_val = self.regs[base + error as usize];
                let sup_val = self.regs[base + suppressed as usize];
                self.regs[base + dst as usize] =
                    heap.alloc_suppressed_error(err_val, sup_val, None);
                Ok(None)
            }
            Instr::ThrowTypeError { msg } => {
                let text = heap.get_str(self.prepared.str_ids[msg as usize]).to_owned();
                Err(JsError::type_error(text))
            }
            Instr::CallSpread {
                dst,
                callee,
                this_reg,
                args_arr,
            } => {
                let callee_val = self.regs[base + callee as usize];
                let recv = self.regs[base + this_reg as usize];
                let args = match self.regs[base + args_arr as usize].as_arr_id() {
                    Some(aid) => heap.get_array(aid).elements.clone(),
                    None => Vec::new(),
                };
                self.invoke(heap, callee_val, recv, &args).map(|v| {
                    self.regs[base + dst as usize] = v;
                    None
                })
            }
            Instr::Throw { val } => Err(JsError::Thrown(self.regs[base + val as usize])),
            Instr::GetIterator { dst, src, is_async } => {
                let v = self.regs[base + src as usize];
                heap.get_iterator(self, v, is_async).map(|it| {
                    self.regs[base + dst as usize] = it;
                    None
                })
            }
            Instr::IterStep {
                dst_val,
                dst_done,
                iter,
            } => {
                let it = self.regs[base + iter as usize];
                heap.iterator_step(self, it).map(|(v, done)| {
                    self.regs[base + dst_val as usize] = v;
                    self.regs[base + dst_done as usize] = JsValue::from_bool(done);
                    None
                })
            }
            Instr::IterClose { iter } => {
                let it = self.regs[base + iter as usize];
                heap.iterator_close(self, it).map(|()| None)
            }
            Instr::Yield { dst, val } => {
                let yielded = self.regs[base + val as usize];
                let finished = self.frames.pop().unwrap();
                let saved_regs = self.regs.split_off(finished.base);
                if let Some(rare) = finished.rare
                    && let Some(gen_obj) = rare.active_gen
                    && let Some(ExoticObject::Generator(g)) =
                        heap.get_object_mut(gen_obj).exotic_mut()
                {
                    g.regs = saved_regs;
                    g.pc = finished.pc;
                    g.local_cells = rare.local_cells;
                    g.arguments_obj = rare.arguments_obj;
                    g.yield_dst = dst;
                    g.status = GeneratorStatus::SuspendedYield;
                }
                Ok(Some(FrameOutcome::Yielded(yielded)))
            }
            Instr::Await { dst, val } => {
                let awaited = self.regs[base + val as usize];
                if self.frames[frame_idx].active_gen().is_some() {
                    let finished = self.frames.pop().unwrap();
                    let saved_regs = self.regs.split_off(finished.base);
                    if let Some(rare) = finished.rare
                        && let Some(gen_obj) = rare.active_gen
                        && let Some(ExoticObject::Generator(g)) =
                            heap.get_object_mut(gen_obj).exotic_mut()
                    {
                        g.regs = saved_regs;
                        g.pc = finished.pc;
                        g.local_cells = rare.local_cells;
                        g.arguments_obj = rare.arguments_obj;
                        g.yield_dst = dst;
                        g.status = GeneratorStatus::SuspendedAwait;
                    }
                    Ok(Some(FrameOutcome::Awaited(awaited)))
                } else {
                    // Top-level await: wrap as Promise, drain microtasks, unwrap settled value.
                    match heap.promise_resolve_value(self, awaited) {
                        Ok(pid) => {
                            if let Err(e) = heap.drain_microtasks(self) {
                                Err(e)
                            } else {
                                match heap.get_object(pid).exotic() {
                                    Some(ExoticObject::Promise(p)) => match p.status {
                                        PromiseStatus::Fulfilled(v) => {
                                            self.regs[base + dst as usize] = v;
                                            Ok(None)
                                        }
                                        PromiseStatus::Rejected(r) => Err(JsError::Thrown(r)),
                                        PromiseStatus::Pending => {
                                            self.regs[base + dst as usize] = JsValue::UNDEFINED;
                                            Ok(None)
                                        }
                                    },
                                    _ => {
                                        self.regs[base + dst as usize] = awaited;
                                        Ok(None)
                                    }
                                }
                            }
                        }
                        Err(e) => Err(e),
                    }
                }
            }
            Instr::NewRegExp {
                dst,
                pattern,
                flags,
            } => {
                let pat = self.prepared.module.strings[pattern as usize].clone();
                let flg = self.prepared.module.strings[flags as usize].clone();
                heap.alloc_regexp(&pat, &flg).map(|oid| {
                    self.regs[base + dst as usize] = JsValue::from_obj_id(oid);
                    None
                })
            }
            Instr::ImportModule { dst, spec, is_json } => {
                let spec_str = self.prepared.module.strings[spec as usize].clone();
                let key = self.resolve_module_key(&spec_str);
                if let Some(&ns) = self.module_cache.get(&key) {
                    self.regs[base + dst as usize] = JsValue::from_obj_id(ns);
                    Ok(None)
                } else {
                    self.load_module(heap, &spec_str, is_json).map(|ns| {
                        self.regs[base + dst as usize] = JsValue::from_obj_id(ns);
                        None
                    })
                }
            }
            Instr::DynamicImport { dst, spec, opts } => {
                let spec_val = self.regs[base + spec as usize];
                let is_json = if opts != u16::MAX {
                    let opts_val = self.regs[base + opts as usize];
                    if let Some(opts_oid) = opts_val.as_obj_id() {
                        let with_key = heap.intern("with");
                        let with_val = heap.get_object_prop(opts_oid, with_key);
                        if let Some(w_oid) = with_val.as_obj_id() {
                            let type_key = heap.intern("type");
                            let t_val = heap.get_object_prop(w_oid, type_key);
                            t_val
                                .as_str_id()
                                .is_some_and(|sid| heap.get_str(sid) == "json")
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                let spec_res = heap
                    .to_string_checked(self, spec_val)
                    .map(|spec_sid| heap.get_str(spec_sid).to_owned());
                let pid = heap.alloc_promise();
                self.regs[base + dst as usize] = JsValue::from_obj_id(pid);
                match spec_res {
                    Ok(spec_str) => match self.load_module(heap, &spec_str, is_json) {
                        Ok(ns) => heap.fulfill_promise_direct(pid, JsValue::from_obj_id(ns)),
                        Err(e) => {
                            let ev = error_to_js_value(heap, e);
                            heap.reject_promise(pid, ev);
                        }
                    },
                    Err(e) => {
                        let ev = error_to_js_value(heap, e);
                        heap.reject_promise(pid, ev);
                    }
                }
                Ok(None)
            }
            Instr::LoadImportMeta { dst } => {
                let key = self
                    .current_module_key()
                    .map(str::to_owned)
                    .unwrap_or_else(|| "<module>".to_owned());
                let meta_oid = if let Some(&oid) = self.module_meta.get(&key) {
                    oid
                } else {
                    let oid = heap.alloc_object_with_proto(None);
                    let url_key = heap.intern("url");
                    let url_str = if key.starts_with('/') {
                        format!("file://{key}")
                    } else {
                        key.clone()
                    };
                    let url_val = JsValue::from_str_id(heap.alloc_string(url_str));
                    heap.set_object_prop(oid, url_key, url_val);
                    self.module_meta.insert(key, oid);
                    oid
                };
                self.regs[base + dst as usize] = JsValue::from_obj_id(meta_oid);
                Ok(None)
            }
            Instr::ExportBinding { name, val } => {
                let key = self.prepared.str_ids[name as usize];
                let v = self.regs[base + val as usize];
                if let Some(ns) = self.frames[frame_idx].module_exports() {
                    heap.set_object_prop(ns, key, v);
                }
                Ok(None)
            }
            Instr::ReexportBinding { name, ns, src_name } => {
                let key = self.prepared.str_ids[name as usize];
                let src_key = self.prepared.str_ids[src_name as usize];
                let src_val = self.regs[base + ns as usize];
                if let Some(src_oid) = src_val.as_obj_id()
                    && let Some(dst_oid) = self.frames[frame_idx].module_exports()
                {
                    heap.add_module_reexport(dst_oid, key, src_oid, src_key);
                }
                Ok(None)
            }
            Instr::ExportStar { ns } => {
                let src_val = self.regs[base + ns as usize];
                if let Some(src_oid) = src_val.as_obj_id()
                    && let Some(dst_oid) = self.frames[frame_idx].module_exports()
                {
                    heap.add_module_export_star(dst_oid, src_oid);
                }
                Ok(None)
            }
            _ => unreachable!("unexpected instruction routed to exec_cold_instr: {instr:?}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_call_from_regs(
        &mut self,
        heap: &mut Heap,
        callee_val: JsValue,
        this_val: JsValue,
        args_start: usize,
        argc: usize,
        dst_idx: usize,
        construct_obj: Option<ObjId>,
    ) -> JsResult<()> {
        if let Some(fid) = callee_val.as_func_id() {
            let cl = heap.get_closure(fid);
            let proto_id = cl.proto_id;
            let effective_this = cl.bound_this.unwrap_or(this_val);
            let (is_gen, is_async) = {
                let p = &self.prepared.module.functions[proto_id as usize];
                (p.is_generator, p.is_async)
            };
            if is_gen || is_async {
                let args: SmallVec<[JsValue; 8]> = self.regs[args_start..args_start + argc]
                    .iter()
                    .copied()
                    .collect();
                let res = self.call_proto(
                    heap,
                    proto_id,
                    Some(fid),
                    effective_this,
                    &args,
                    construct_obj,
                )?;
                self.regs[dst_idx] = res;
                return Ok(());
            }
            return self.push_frame_from_regs(
                heap,
                proto_id,
                Some(fid),
                effective_this,
                args_start,
                argc,
                Some(dst_idx),
                construct_obj,
            );
        }
        if let Some(nid) = callee_val.as_native_fn_id() {
            let func = heap.native_fn(nid).func;
            let res = self.call_native_from_regs(heap, func, this_val, args_start, argc)?;
            self.regs[dst_idx] = res;
            return Ok(());
        }
        if let Some(oid) = callee_val.as_obj_id() {
            match heap.get_object(oid).exotic() {
                Some(ExoticObject::PromiseResolver { .. }) => {
                    let args: SmallVec<[JsValue; 8]> = self.regs[args_start..args_start + argc]
                        .iter()
                        .copied()
                        .collect();
                    let res = invoke_promise_resolver(heap, self, oid, &args)?;
                    self.regs[dst_idx] = res;
                    return Ok(());
                }
                Some(ExoticObject::BoundNative { func, state }) => {
                    let (func, state) = (*func, *state);
                    let state_val = JsValue::from_obj_id(state);
                    let root_mark = heap.push_gc_root(state_val);
                    let res = self.call_native_from_regs(heap, func, state_val, args_start, argc);
                    heap.truncate_gc_roots(root_mark);
                    self.regs[dst_idx] = res?;
                    return Ok(());
                }
                Some(ExoticObject::BoundFunction(bf)) => {
                    let target = bf.target;
                    let bound_this = bf.bound_this;
                    let mut final_args: SmallVec<[JsValue; 8]> =
                        SmallVec::with_capacity(bf.bound_args.len() + argc);
                    final_args.extend_from_slice(&bf.bound_args);
                    final_args.extend_from_slice(&self.regs[args_start..args_start + argc]);
                    let res = self.invoke(heap, target, bound_this, &final_args)?;
                    self.regs[dst_idx] = res;
                    return Ok(());
                }
                Some(ExoticObject::Proxy(_)) => {
                    let args: SmallVec<[JsValue; 8]> = self.regs[args_start..args_start + argc]
                        .iter()
                        .copied()
                        .collect();
                    let res = heap.proxy_apply(self, oid, this_val, &args)?;
                    self.regs[dst_idx] = res;
                    return Ok(());
                }
                _ => {}
            }
            let call_fn = heap.get_object_prop(oid, self.prepared.call_key);
            if let Some(nid) = call_fn.as_native_fn_id() {
                let func = heap.native_fn(nid).func;
                let res = self.call_native_from_regs(heap, func, this_val, args_start, argc)?;
                self.regs[dst_idx] = res;
                return Ok(());
            }
        }
        Err(JsError::type_error(format!(
            "{} is not a function",
            heap.value_to_string(callee_val)
        )))
    }

    #[inline(always)]
    fn call_native_from_regs(
        &mut self,
        heap: &mut Heap,
        func: NativeFn,
        this_val: JsValue,
        args_start: usize,
        argc: usize,
    ) -> JsResult<JsValue> {
        match argc {
            0 => func(heap, self, this_val, &[]),
            1 => {
                let args = [self.regs[args_start]];
                func(heap, self, this_val, &args)
            }
            2 => {
                let args = [self.regs[args_start], self.regs[args_start + 1]];
                func(heap, self, this_val, &args)
            }
            _ => {
                let args: SmallVec<[JsValue; 8]> =
                    SmallVec::from_slice(&self.regs[args_start..args_start + argc]);
                func(heap, self, this_val, &args)
            }
        }
    }

    fn handle_exception(&mut self, heap: &mut Heap, err: &JsError, min_depth: usize) -> bool {
        let thrown = match err {
            JsError::Thrown(v) => *v,
            JsError::Runtime { kind, message } => {
                let k = heap.intern(kind);
                let m = heap.alloc_string(message.clone());
                JsValue::from_err_id(heap.alloc_error(k, m))
            }
        };

        while self.frames.len() > min_depth {
            let idx = self.frames.len() - 1;
            let proto_id = self.frames[idx].proto_id as usize;
            let fault_pc = self.frames[idx].pc.saturating_sub(1) as u32;
            let handlers = &self.prepared.module.functions[proto_id].handlers;
            if let Some(handler) = handlers
                .iter()
                .find(|h| fault_pc >= h.try_start && fault_pc < h.try_end)
            {
                let base = self.frames[idx].base;
                self.regs[base + handler.catch_reg as usize] = thrown;
                self.frames[idx].pc = handler.catch_pc as usize;
                return true;
            }
            let popped = self.frames.pop().unwrap();
            self.regs.truncate(popped.base);
        }
        false
    }

    /// Collects unreachable heap objects using all active VM and native roots.
    pub fn maybe_gc(&self, heap: &mut Heap) {
        let mut roots = Vec::with_capacity(
            self.regs.len()
                + self.frames.len() * 4
                + self.module_cache.len()
                + self.module_meta.len()
                + self.module_states.len(),
        );
        roots.extend_from_slice(&self.regs);
        roots.extend_from_slice(&self.prepared.consts);
        for &v in &self.prepared.template_cache {
            if v != JsValue::EMPTY {
                roots.push(v);
            }
        }
        for state in self.module_states.values() {
            match state {
                ModuleEvalState::Instantiated { eval_fn, .. }
                | ModuleEvalState::Evaluating { eval_fn } => roots.push(*eval_fn),
                ModuleEvalState::Failed(JsError::Thrown(val)) => roots.push(*val),
                ModuleEvalState::Linked
                | ModuleEvalState::Evaluated
                | ModuleEvalState::Failed(JsError::Runtime { .. }) => {}
            }
        }
        for &oid in self.module_cache.values() {
            roots.push(JsValue::from_obj_id(oid));
        }
        for &oid in self.module_meta.values() {
            roots.push(JsValue::from_obj_id(oid));
        }
        let mut root_upvalues = Vec::new();
        for f in &self.frames {
            roots.push(f.this_val);
            if let Some(cid) = f.closure_id {
                roots.push(JsValue::from_func_id(cid));
            }
            if let Some(rare) = &f.rare {
                roots.push(rare.new_target);
                if let Some(oid) = rare.construct_obj {
                    roots.push(JsValue::from_obj_id(oid));
                }
                if let Some(arg_oid) = rare.arguments_obj {
                    roots.push(JsValue::from_obj_id(arg_oid));
                }
                if let Some(gen_oid) = rare.active_gen {
                    roots.push(JsValue::from_obj_id(gen_oid));
                }
                if let Some(ns_oid) = rare.module_exports {
                    roots.push(JsValue::from_obj_id(ns_oid));
                }
                for &oid in &rare.with_stack {
                    roots.push(JsValue::from_obj_id(oid));
                }
                root_upvalues.extend_from_slice(&rare.local_cells);
            }
        }
        for &oid in &self.temp_roots {
            roots.push(JsValue::from_obj_id(oid));
        }
        heap.collect_garbage_with_upvalues(&roots, &root_upvalues);
    }

    fn eval_super_call(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        base: usize,
        args_start: u16,
        argc: u16,
    ) -> JsResult<JsValue> {
        let Some(fid) = self.frames[frame_idx].closure_id else {
            return Err(JsError::reference_error("super() outside constructor"));
        };
        let super_ctor = heap.get_closure(fid).super_ctor;
        let field_init = heap.get_closure(fid).field_init;
        let Some(sc) = super_ctor else {
            return Err(JsError::type_error("Super constructor is not defined"));
        };
        let args: Vec<JsValue> = if argc == u16::MAX {
            match self.regs[base + args_start as usize].as_arr_id() {
                Some(aid) => heap.get_array(aid).elements.clone(),
                None => Vec::new(),
            }
        } else {
            self.regs[base + args_start as usize..base + args_start as usize + argc as usize]
                .to_vec()
        };
        let cur_this = self.frames[frame_idx].this_val;
        let cur_construct = self.frames[frame_idx].construct_obj();
        let res_val = if let Some(sfid) = sc.as_func_id() {
            let s_proto_id = heap.get_closure(sfid).proto_id;
            let s_super = heap.get_closure(sfid).super_ctor;
            let s_field_init = heap.get_closure(sfid).field_init;
            if s_super.is_none()
                && let Some(fi) = s_field_init
            {
                self.invoke(heap, fi, cur_this, &[])?;
            }
            self.call_proto(heap, s_proto_id, Some(sfid), cur_this, &args, cur_construct)?
        } else {
            self.construct_value(heap, sc, &args)?
        };
        let effective_this = if res_val.is_object_like() {
            self.frames[frame_idx].this_val = res_val;
            if let Some(oid) = res_val.as_obj_id() {
                self.frames[frame_idx].rare_mut().construct_obj = Some(oid);
            }
            res_val
        } else {
            cur_this
        };
        if let Some(fi) = field_init {
            self.invoke(heap, fi, effective_this, &[])?;
        }
        Ok(effective_this)
    }

    fn eval_super_get(
        &mut self,
        heap: &mut Heap,
        frame_idx: usize,
        pkey: PropKey,
    ) -> JsResult<JsValue> {
        let Some(fid) = self.frames[frame_idx].closure_id else {
            return Err(JsError::reference_error("super property outside method"));
        };
        let home = heap.get_closure(fid).home_object;
        let receiver = self.frames[frame_idx].this_val;
        let super_obj = match home {
            Some(h) if h.is_object() => heap
                .get_object(h.as_obj_id().unwrap())
                .prototype
                .map(JsValue::from_obj_id),
            Some(h) if h.is_function() => heap.get_closure(h.as_func_id().unwrap()).super_ctor,
            _ => None,
        };
        let Some(super_target) = super_obj else {
            return Ok(JsValue::UNDEFINED);
        };
        if let Some(soid) = super_target.as_obj_id() {
            if let Some((_, attrs, raw)) = heap.lookup_prop_in_chain(soid, pkey) {
                if let sje_runtime::PropKind::Accessor { get, .. } = attrs.kind {
                    if get.is_callable() {
                        return self.invoke(heap, get, receiver, &[]);
                    }
                    return Ok(JsValue::UNDEFINED);
                }
                return Ok(raw);
            }
            return Ok(JsValue::UNDEFINED);
        }
        heap.get_prop_key_invoker(self, super_target, pkey)
    }
}

fn alloc_arguments_obj(heap: &mut Heap, args: &[JsValue]) -> ObjId {
    let obj = heap.alloc_object();
    for (i, &v) in args.iter().enumerate() {
        let k = heap.intern(&i.to_string());
        heap.set_object_prop(obj, k, v);
    }
    let len_key = heap.well_known.length;
    let _ = heap.object_define_own_property(
        obj,
        PropKey::Str(len_key),
        Some(JsValue::from_i32(args.len() as i32)),
        Some(true),
        None,
        None,
        Some(false),
        Some(true),
    );
    let sym_iter = heap.well_known_symbols.iterator;
    let arr_iter = heap.get_object_symbol_prop(heap.protos.array_proto, sym_iter);
    heap.set_object_symbol_prop(obj, sym_iter, arr_iter);
    obj
}

fn rebase_instr(instr: &mut Instr, str_off: u32, const_off: u32, fn_off: u32, site_off: u32) {
    match instr {
        Instr::LoadConst { idx, .. } => *idx += const_off,
        Instr::GetTemplateObject { site_id, .. } => *site_id += site_off,
        Instr::GetGlobal { name, .. }
        | Instr::GetGlobalOrUndef { name, .. }
        | Instr::SetGlobal { name, .. }
        | Instr::GetWithVar { name, .. }
        | Instr::SetWithVar { name, .. } => *name += str_off,
        Instr::GetProp { key, .. }
        | Instr::SetProp { key, .. }
        | Instr::DefineOwnProp { key, .. }
        | Instr::CallMethod { key, .. }
        | Instr::GetSuperProp { key, .. } => *key += str_off,
        Instr::ThrowTypeError { msg } => *msg += str_off,
        Instr::MakeClosure { proto_id, .. } | Instr::CallKnown { proto_id, .. } => {
            *proto_id += fn_off;
        }
        Instr::NewRegExp { pattern, flags, .. } => {
            *pattern += str_off;
            *flags += str_off;
        }
        Instr::ImportModule { spec, .. } => *spec += str_off,
        Instr::ExportBinding { name, .. } => *name += str_off,
        Instr::ReexportBinding { name, src_name, .. } => {
            *name += str_off;
            *src_name += str_off;
        }
        _ => {}
    }
}

fn normalize_relative_spec(referrer: &str, spec: &str) -> String {
    let base_dir = match referrer.rfind('/') {
        Some(idx) => &referrer[..idx],
        None => "",
    };
    let is_abs = base_dir.starts_with('/');
    let mut parts: Vec<&str> = base_dir.split('/').filter(|s| !s.is_empty()).collect();
    for seg in spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    if is_abs {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    }
}

impl JsInvoker for Vm {
    fn eval_source(&mut self, heap: &mut Heap, source: &str) -> JsResult<JsValue> {
        let module =
            compile_source(source, "<eval>").map_err(|e| JsError::syntax_error(e.message))?;
        let entry_proto = self.append_module(module, heap);
        let global_this = JsValue::from_obj_id(heap.global_obj);
        self.call_proto(heap, entry_proto, None, global_this, &[], None)
    }

    fn resume_generator(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        val: JsValue,
        kind: GeneratorResumeKind,
    ) -> JsResult<JsValue> {
        let status = match heap.get_object(gen_obj).exotic() {
            Some(ExoticObject::Generator(g)) if !g.is_async => g.status,
            _ => return Err(JsError::type_error("Incompatible generator receiver")),
        };
        match status {
            GeneratorStatus::Executing | GeneratorStatus::SuspendedAwait => {
                return Err(JsError::type_error("Generator is already running"));
            }
            GeneratorStatus::Completed => {
                return match kind {
                    GeneratorResumeKind::Next => {
                        Ok(make_iter_result(heap, JsValue::UNDEFINED, true))
                    }
                    GeneratorResumeKind::Return => Ok(make_iter_result(heap, val, true)),
                    GeneratorResumeKind::Throw => Err(JsError::Thrown(val)),
                };
            }
            GeneratorStatus::SuspendedStart => match kind {
                GeneratorResumeKind::Return => {
                    Self::mark_gen_completed(heap, gen_obj);
                    return Ok(make_iter_result(heap, val, true));
                }
                GeneratorResumeKind::Throw => {
                    Self::mark_gen_completed(heap, gen_obj);
                    return Err(JsError::Thrown(val));
                }
                GeneratorResumeKind::Next => {}
            },
            GeneratorStatus::SuspendedYield => {}
        }

        let entry_depth = self.frames.len();
        let outcome = if kind == GeneratorResumeKind::Return {
            if let Some((handler_pc, ret_reg)) = self.find_return_handler(heap, gen_obj) {
                self.push_suspended_gen_return_frame(heap, gen_obj, val, handler_pc, ret_reg)?;
                self.run_loop_outcome(heap, entry_depth)
            } else {
                Self::mark_gen_completed(heap, gen_obj);
                return Ok(make_iter_result(heap, val, true));
            }
        } else {
            let resume_arg = match kind {
                GeneratorResumeKind::Next => Some((val, false)),
                GeneratorResumeKind::Throw => Some((val, true)),
                GeneratorResumeKind::Return => None,
            };
            let injected = self.push_suspended_gen_frame(heap, gen_obj, resume_arg)?;
            if let Some(err) = injected {
                if self.handle_exception(heap, &err, entry_depth) {
                    self.run_loop_outcome(heap, entry_depth)
                } else {
                    while self.frames.len() > entry_depth {
                        let frame = self.frames.pop().unwrap();
                        self.regs.truncate(frame.base);
                    }
                    Err(err)
                }
            } else {
                self.run_loop_outcome(heap, entry_depth)
            }
        };
        match outcome {
            Ok(FrameOutcome::Yielded(v)) => Ok(make_iter_result(heap, v, false)),
            Ok(FrameOutcome::Returned(v)) => {
                Self::mark_gen_completed(heap, gen_obj);
                Ok(make_iter_result(heap, v, true))
            }
            Ok(FrameOutcome::Awaited(v)) => Ok(make_iter_result(heap, v, false)),
            Err(e) => {
                while self.frames.len() > entry_depth {
                    let frame = self.frames.pop().unwrap();
                    self.regs.truncate(frame.base);
                }
                Self::mark_gen_completed(heap, gen_obj);
                Err(e)
            }
        }
    }

    fn resume_async(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        is_throw: bool,
    ) -> JsResult<()> {
        let (is_gen, status) = match heap.get_object(gen_obj).exotic() {
            Some(ExoticObject::Generator(g)) => (g.is_generator, g.status),
            _ => return Ok(()),
        };
        if is_gen {
            if status != GeneratorStatus::SuspendedAwait {
                return Ok(());
            }
            self.step_async_gen(heap, gen_obj, promise_id, val, is_throw)?;
            self.drain_async_gen_queue(heap, gen_obj)
        } else {
            self.drive_async_frame(heap, gen_obj, promise_id, Some((val, is_throw)))
        }
    }

    fn resume_async_generator(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        val: JsValue,
        kind: GeneratorResumeKind,
    ) -> JsResult<JsValue> {
        let step_promise = heap.alloc_promise();
        let should_drain = match heap.get_object_mut(gen_obj).exotic_mut() {
            Some(ExoticObject::Generator(g)) if g.is_async && g.is_generator => {
                g.async_queue.push_back(AsyncGenRequest {
                    kind,
                    val,
                    promise_id: step_promise,
                });
                g.async_queue.len() == 1
                    && !matches!(
                        g.status,
                        GeneratorStatus::Executing | GeneratorStatus::SuspendedAwait
                    )
            }
            _ => {
                let ev = error_to_js_value(
                    heap,
                    JsError::type_error("Incompatible async generator receiver"),
                );
                heap.reject_promise(step_promise, ev);
                return Ok(JsValue::from_obj_id(step_promise));
            }
        };
        if should_drain {
            let root_len = self.temp_roots.len();
            self.temp_roots.push(gen_obj);
            self.temp_roots.push(step_promise);
            let res = self.drain_async_gen_queue(heap, gen_obj);
            self.temp_roots.truncate(root_len);
            res?;
        }
        Ok(JsValue::from_obj_id(step_promise))
    }

    fn finish_async_gen_return(
        &mut self,
        heap: &mut Heap,
        gen_obj: ObjId,
        promise_id: ObjId,
        val: JsValue,
        is_rejected: bool,
    ) -> JsResult<()> {
        let resume = match heap.get_object_mut(gen_obj).exotic_mut() {
            Some(ExoticObject::Generator(g)) => {
                let r = g.awaiting_return_resume;
                g.awaiting_return_resume = false;
                r
            }
            _ => false,
        };
        if resume {
            if is_rejected {
                self.step_async_gen(heap, gen_obj, promise_id, val, true)?;
            } else if let Some((handler_pc, ret_reg)) = self.find_return_handler(heap, gen_obj) {
                self.step_async_gen_return(heap, gen_obj, promise_id, val, handler_pc, ret_reg)?;
            } else {
                Self::pop_async_gen_request(heap, gen_obj);
                Self::mark_gen_completed(heap, gen_obj);
                let r = make_iter_result(heap, val, true);
                heap.fulfill_promise_direct(promise_id, r);
            }
        } else {
            Self::pop_async_gen_request(heap, gen_obj);
            Self::mark_gen_completed(heap, gen_obj);
            if is_rejected {
                heap.reject_promise(promise_id, val);
            } else {
                let r = make_iter_result(heap, val, true);
                heap.fulfill_promise_direct(promise_id, r);
            }
        }
        self.drain_async_gen_queue(heap, gen_obj)
    }

    fn invoke(
        &mut self,
        heap: &mut Heap,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if let Some(fid) = callee.as_func_id() {
            let cl = heap.get_closure(fid);
            let proto_id = cl.proto_id;
            let effective_this = cl.bound_this.unwrap_or(this_val);
            return self.call_proto(heap, proto_id, Some(fid), effective_this, args, None);
        }
        if let Some(nid) = callee.as_native_fn_id() {
            let func = heap.native_fn(nid).func;
            return func(heap, self, this_val, args);
        }
        if let Some(oid) = callee.as_obj_id() {
            match heap.get_object(oid).exotic() {
                Some(ExoticObject::PromiseResolver { .. }) => {
                    return invoke_promise_resolver(heap, self, oid, args);
                }
                Some(ExoticObject::BoundNative { func, state }) => {
                    let (func, state) = (*func, *state);
                    let root_mark = heap.push_gc_root(JsValue::from_obj_id(state));
                    let res = func(heap, self, JsValue::from_obj_id(state), args);
                    heap.truncate_gc_roots(root_mark);
                    return res;
                }
                Some(ExoticObject::BoundFunction(bf)) => {
                    let target = bf.target;
                    let bound_this = bf.bound_this;
                    let mut final_args: SmallVec<[JsValue; 8]> =
                        SmallVec::with_capacity(bf.bound_args.len() + args.len());
                    final_args.extend_from_slice(&bf.bound_args);
                    final_args.extend_from_slice(args);
                    return self.invoke(heap, target, bound_this, &final_args);
                }
                Some(ExoticObject::Proxy(_)) => {
                    return heap.proxy_apply(self, oid, this_val, args);
                }
                _ => {}
            }
            let call_fn = heap.get_object_prop(oid, self.prepared.call_key);
            if let Some(nid) = call_fn.as_native_fn_id() {
                let func = heap.native_fn(nid).func;
                return func(heap, self, this_val, args);
            }
        }
        Err(JsError::type_error(format!(
            "{} is not a function",
            heap.value_to_string(callee)
        )))
    }

    fn construct_value(
        &mut self,
        heap: &mut Heap,
        target: JsValue,
        args: &[JsValue],
    ) -> JsResult<JsValue> {
        if let Some(fid) = target.as_func_id() {
            let proto_obj = heap.closure_prototype(fid);
            let inst = heap.alloc_object_with_proto(Some(proto_obj));
            let cl_proto = heap.get_closure(fid).proto_id;
            let has_super = heap.get_closure(fid).super_ctor.is_some();
            let field_init = heap.get_closure(fid).field_init;
            if !has_super && let Some(fi) = field_init {
                self.invoke(heap, fi, JsValue::from_obj_id(inst), &[])?;
            }
            return self.call_proto(
                heap,
                cl_proto,
                Some(fid),
                JsValue::from_obj_id(inst),
                args,
                Some(inst),
            );
        }
        if let Some(oid) = target.as_obj_id() {
            if let Some(ExoticObject::BoundFunction(bf)) = heap.get_object(oid).exotic() {
                let inner_target = bf.target;
                let mut final_args: SmallVec<[JsValue; 8]> =
                    SmallVec::with_capacity(bf.bound_args.len() + args.len());
                final_args.extend_from_slice(&bf.bound_args);
                final_args.extend_from_slice(args);
                return self.construct_value(heap, inner_target, &final_args);
            }
            if heap.is_proxy_obj(oid) {
                return heap.proxy_construct(self, oid, args, target);
            }
            let no_ctor = heap.intern("__no_construct__");
            if heap.get_object_prop(oid, no_ctor).as_bool() == Some(true) {
                return Err(JsError::type_error("Target is not a constructor"));
            }
            if let Some(nid) = heap
                .get_object_prop(oid, self.prepared.construct_key)
                .as_native_fn_id()
            {
                let func = heap.native_fn(nid).func;
                return func(heap, self, JsValue::UNDEFINED, args);
            }
        }
        self.invoke(heap, target, JsValue::UNDEFINED, args)
    }
}

#[inline(always)]
fn get_object_prop_proto_ic_fast(heap: &Heap, oid: ObjId, ic_ext: &VmIcExt) -> Option<JsValue> {
    if let VmIcExt::ProtoRead {
        gc_epoch,
        recv_shape,
        proto_oid,
        proto_shape,
        proto_slot,
    } = *ic_ext
        && gc_epoch == heap.gc_collections
    {
        let obj = heap.get_object(oid);
        if obj.shape_id == recv_shape && obj.prototype == Some(proto_oid) && obj.is_fast_shape() {
            let proto = heap.get_object(proto_oid);
            if proto.shape_id == proto_shape && proto.is_fast_shape() {
                return Some(proto.slots[proto_slot as usize]);
            }
        }
    }
    None
}

#[cold]
fn try_populate_proto_read(
    heap: &Heap,
    oid: ObjId,
    key_id: StrId,
    ic: &ShapeIc,
    ic_ext: &mut VmIcExt,
) {
    let obj = heap.get_object(oid);
    if obj.shape_id == ic.shape_id || !obj.is_fast_shape() {
        return;
    }
    if heap.shapes.lookup_slot(obj.shape_id, key_id).is_some() {
        return;
    }
    if let Some(proto_oid) = obj.prototype {
        let proto = heap.get_object(proto_oid);
        if proto.is_fast_shape()
            && let Some(proto_slot) = heap.shapes.lookup_slot(proto.shape_id, key_id)
        {
            *ic_ext = VmIcExt::ProtoRead {
                gc_epoch: heap.gc_collections,
                recv_shape: obj.shape_id,
                proto_oid,
                proto_shape: proto.shape_id,
                proto_slot,
            };
        }
    }
}

#[inline(always)]
fn set_object_prop_transition_ic_fast(
    heap: &mut Heap,
    oid: ObjId,
    value: JsValue,
    ic_ext: &VmIcExt,
) -> bool {
    if let VmIcExt::TransitionStore {
        gc_epoch,
        from_shape,
        to_shape,
        proto1,
        proto2,
    } = *ic_ext
        && gc_epoch == heap.gc_collections
    {
        let obj = heap.get_object(oid);
        if obj.shape_id == from_shape && obj.is_fast_shape() {
            let chain_ok = match proto1 {
                None => obj.prototype.is_none(),
                Some((p1_oid, p1_shape)) => {
                    if obj.prototype == Some(p1_oid) {
                        let p1 = heap.get_object(p1_oid);
                        if p1.shape_id == p1_shape && p1.is_fast_shape() {
                            match proto2 {
                                None => p1.prototype.is_none(),
                                Some((p2_oid, p2_shape)) => {
                                    if p1.prototype == Some(p2_oid) {
                                        let p2 = heap.get_object(p2_oid);
                                        p2.shape_id == p2_shape
                                            && p2.is_fast_shape()
                                            && p2.prototype.is_none()
                                    } else {
                                        false
                                    }
                                }
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
            };
            if chain_ok {
                let obj = heap.get_object_mut(oid);
                obj.shape_id = to_shape;
                obj.slots.push(value);
                let slots_ptr = obj.slots.as_mut_ptr() as *mut u64;
                heap.fast_objects[oid.index()] = FastObjectView {
                    slots: slots_ptr,
                    shape_id: to_shape,
                    flags: 0,
                };
                return true;
            }
        }
    }
    false
}

#[cold]
fn try_populate_transition_store(
    heap: &Heap,
    oid: ObjId,
    from_shape: u32,
    key_id: StrId,
    ic_ext: &mut VmIcExt,
) {
    let obj = heap.get_object(oid);
    let to_shape = obj.shape_id;
    if to_shape == from_shape
        || !obj.is_fast_shape()
        || heap.shapes.lookup_transition(from_shape, key_id) != Some(to_shape)
    {
        return;
    }
    let (proto1, proto2) = match obj.prototype {
        None => (None, None),
        Some(p1_oid) => {
            let p1 = heap.get_object(p1_oid);
            if !p1.is_fast_shape() || heap.shapes.lookup_slot(p1.shape_id, key_id).is_some() {
                return;
            }
            let p2_entry = match p1.prototype {
                None => None,
                Some(p2_oid) => {
                    let p2 = heap.get_object(p2_oid);
                    if !p2.is_fast_shape()
                        || p2.prototype.is_some()
                        || heap.shapes.lookup_slot(p2.shape_id, key_id).is_some()
                    {
                        return;
                    }
                    Some((p2_oid, p2.shape_id))
                }
            };
            (Some((p1_oid, p1.shape_id)), p2_entry)
        }
    };
    *ic_ext = VmIcExt::TransitionStore {
        gc_epoch: heap.gc_collections,
        from_shape,
        to_shape,
        proto1,
        proto2,
    };
}
