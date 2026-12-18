//! Register-based bytecode VM with flat register stack and monomorphic inline caches.

use std::hint::cold_path;

use sje_compiler::{CompiledModule, ConstValue, Instr};
use sje_runtime::{Heap, JsClosure, JsError, JsInvoker, JsResult, ShapeIc, UpvalueId};
use sje_value::{FuncId, JsValue, ObjId, StrId};
use smallvec::SmallVec;

/// Runtime-prepared view of a [`CompiledModule`] with pre-interned strings,
/// pre-materialized `JsValue` constants, and per-function inline cache tables.
pub struct PreparedModule {
    pub module: CompiledModule,
    pub str_ids: Vec<StrId>,
    pub consts: Vec<JsValue>,
    pub ics: Vec<Vec<ShapeIc>>,
    pub call_key: StrId,
}

impl PreparedModule {
    /// Interns all module strings and materializes constants onto `heap`.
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
        let call_key = heap.intern("__call__");
        Self {
            module,
            str_ids,
            consts,
            ics,
            call_key,
        }
    }
}

struct CallFrame {
    proto_id: u32,
    closure_id: Option<FuncId>,
    base: usize,
    pc: usize,
    this_val: JsValue,
    ret_dst: Option<usize>,
    local_cells: SmallVec<[UpvalueId; 4]>,
    construct_obj: Option<ObjId>,
}

/// High-performance register bytecode virtual machine.
pub struct Vm {
    pub prepared: PreparedModule,
    regs: Vec<JsValue>,
    frames: Vec<CallFrame>,
}

impl Vm {
    /// Prepares `module` on `heap` and creates a VM ready for execution.
    pub fn new(module: CompiledModule, heap: &mut Heap) -> Self {
        let prepared = PreparedModule::prepare(module, heap);
        Self {
            prepared,
            regs: Vec::with_capacity(4096),
            frames: Vec::with_capacity(128),
        }
    }

    /// Executes the module's top-level entry (`functions[0]`) and returns its completion value.
    pub fn run(&mut self, heap: &mut Heap) -> JsResult<JsValue> {
        let global_this = JsValue::from_obj_id(heap.global_obj);
        self.call_proto(heap, 0, None, global_this, &[], None)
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
        let result = self.run_loop(heap, entry_depth);
        if result.is_err() {
            // Unwind any remaining frames belonging to this invocation.
            while self.frames.len() > entry_depth {
                let frame = self.frames.pop().unwrap();
                self.regs.truncate(frame.base);
            }
        }
        result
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

        self.frames.push(CallFrame {
            proto_id,
            closure_id,
            base,
            pc: 0,
            this_val,
            ret_dst,
            local_cells,
            construct_obj,
        });
        Ok(())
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
        self.regs.resize(base + num_regs, JsValue::UNDEFINED);

        let arity = proto.arity as usize;
        let copy_n = argc.min(arity);
        for i in 0..copy_n {
            self.regs[base + i] = self.regs[caller_args_start + i];
        }
        if proto.has_rest {
            let rest = if argc > arity {
                self.regs[caller_args_start + arity..caller_args_start + argc].to_vec()
            } else {
                Vec::new()
            };
            let arr_id = heap.alloc_array(rest);
            self.regs[base + arity] = JsValue::from_arr_id(arr_id);
        }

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

        self.frames.push(CallFrame {
            proto_id,
            closure_id,
            base,
            pc: 0,
            this_val,
            ret_dst,
            local_cells,
            construct_obj,
        });
        Ok(())
    }

    fn run_loop(&mut self, heap: &mut Heap, min_depth: usize) -> JsResult<JsValue> {
        loop {
            let frame_idx = self.frames.len() - 1;
            let proto_id = self.frames[frame_idx].proto_id as usize;
            let base = self.frames[frame_idx].base;
            let pc = self.frames[frame_idx].pc;
            let instr = self.prepared.module.functions[proto_id].code[pc];
            self.frames[frame_idx].pc = pc + 1;

            let step_res: JsResult<Option<JsValue>> = match instr {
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
                Instr::GetGlobal { dst, name } => {
                    let key = self.prepared.str_ids[name as usize];
                    match heap.get_global(key) {
                        Some(v) => {
                            self.regs[base + dst as usize] = v;
                            Ok(None)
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
                Instr::SetGlobal { name, src } => {
                    let key = self.prepared.str_ids[name as usize];
                    let val = self.regs[base + src as usize];
                    heap.set_global_by_id(key, val);
                    Ok(None)
                }
                Instr::GetLocalCell { dst, slot } => {
                    let uid = self.frames[frame_idx].local_cells[slot as usize];
                    self.regs[base + dst as usize] = heap.get_upvalue(uid);
                    Ok(None)
                }
                Instr::SetLocalCell { slot, src } => {
                    let uid = self.frames[frame_idx].local_cells[slot as usize];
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
                Instr::Add { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if a.is_i32() && b.is_i32() {
                        self.regs[base + dst as usize] =
                            match a.as_i32_unchecked().checked_add(b.as_i32_unchecked()) {
                                Some(s) => JsValue::from_i32(s),
                                None => JsValue::from_f64(
                                    (a.as_i32_unchecked() as f64) + (b.as_i32_unchecked() as f64),
                                ),
                            };
                        Ok(None)
                    } else if a.is_number() && b.is_number() {
                        self.regs[base + dst as usize] = a.add_numbers(b);
                        Ok(None)
                    } else {
                        heap.add_checked(self, a, b).map(|v| {
                            self.regs[base + dst as usize] = v;
                            None
                        })
                    }
                }
                Instr::AddIntImm { dst, lhs, imm } => {
                    let a = self.regs[base + lhs as usize];
                    if a.is_i32() {
                        self.regs[base + dst as usize] = match a
                            .as_i32_unchecked()
                            .checked_add(imm as i32)
                        {
                            Some(s) => JsValue::from_i32(s),
                            None => JsValue::from_f64((a.as_i32_unchecked() as f64) + (imm as f64)),
                        };
                        Ok(None)
                    } else {
                        heap.add_checked(self, a, JsValue::from_i32(imm as i32))
                            .map(|v| {
                                self.regs[base + dst as usize] = v;
                                None
                            })
                    }
                }
                Instr::Sub { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if a.is_i32() && b.is_i32() {
                        self.regs[base + dst as usize] =
                            match a.as_i32_unchecked().checked_sub(b.as_i32_unchecked()) {
                                Some(d) => JsValue::from_i32(d),
                                None => JsValue::from_f64(
                                    (a.as_i32_unchecked() as f64) - (b.as_i32_unchecked() as f64),
                                ),
                            };
                        Ok(None)
                    } else if a.is_number() && b.is_number() {
                        self.regs[base + dst as usize] = a.sub_numbers(b);
                        Ok(None)
                    } else {
                        heap.sub_checked(self, a, b).map(|v| {
                            self.regs[base + dst as usize] = v;
                            None
                        })
                    }
                }
                Instr::SubIntImm { dst, lhs, imm } => {
                    let a = self.regs[base + lhs as usize];
                    if a.is_i32() {
                        self.regs[base + dst as usize] = match a
                            .as_i32_unchecked()
                            .checked_sub(imm as i32)
                        {
                            Some(d) => JsValue::from_i32(d),
                            None => JsValue::from_f64((a.as_i32_unchecked() as f64) - (imm as f64)),
                        };
                        Ok(None)
                    } else {
                        heap.sub_checked(self, a, JsValue::from_i32(imm as i32))
                            .map(|v| {
                                self.regs[base + dst as usize] = v;
                                None
                            })
                    }
                }
                Instr::Mul { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if a.is_number() && b.is_number() {
                        self.regs[base + dst as usize] = a.mul_numbers(b);
                        Ok(None)
                    } else {
                        heap.mul_checked(self, a, b).map(|v| {
                            self.regs[base + dst as usize] = v;
                            None
                        })
                    }
                }
                Instr::Div { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if a.is_number() && b.is_number() {
                        self.regs[base + dst as usize] = a.div_numbers(b);
                        Ok(None)
                    } else {
                        heap.div_checked(self, a, b).map(|v| {
                            self.regs[base + dst as usize] = v;
                            None
                        })
                    }
                }
                Instr::Rem { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if a.is_number() && b.is_number() {
                        self.regs[base + dst as usize] = a.rem_numbers(b);
                        Ok(None)
                    } else {
                        heap.rem_checked(self, a, b).map(|v| {
                            self.regs[base + dst as usize] = v;
                            None
                        })
                    }
                }
                Instr::Pow { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    heap.pow_checked(self, a, b).map(|v| {
                        self.regs[base + dst as usize] = v;
                        None
                    })
                }
                Instr::Neg { dst, src } => {
                    let v = self.regs[base + src as usize];
                    heap.neg_checked(self, v).map(|res| {
                        self.regs[base + dst as usize] = res;
                        None
                    })
                }
                Instr::BitNot { dst, src } => {
                    let v = self.regs[base + src as usize];
                    if let Some(i) = v.as_i32() {
                        self.regs[base + dst as usize] = JsValue::from_i32(!i);
                        Ok(None)
                    } else {
                        heap.bit_not_checked(self, v).map(|res| {
                            self.regs[base + dst as usize] = res;
                            None
                        })
                    }
                }
                Instr::BitAnd { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                        self.regs[base + dst as usize] = JsValue::from_i32(ia & ib);
                        Ok(None)
                    } else {
                        heap.bit_op_checked(self, 0, a, b).map(|res| {
                            self.regs[base + dst as usize] = res;
                            None
                        })
                    }
                }
                Instr::BitOr { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                        self.regs[base + dst as usize] = JsValue::from_i32(ia | ib);
                        Ok(None)
                    } else {
                        heap.bit_op_checked(self, 1, a, b).map(|res| {
                            self.regs[base + dst as usize] = res;
                            None
                        })
                    }
                }
                Instr::BitXor { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                        self.regs[base + dst as usize] = JsValue::from_i32(ia ^ ib);
                        Ok(None)
                    } else {
                        heap.bit_op_checked(self, 2, a, b).map(|res| {
                            self.regs[base + dst as usize] = res;
                            None
                        })
                    }
                }
                Instr::Shl { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                        self.regs[base + dst as usize] =
                            JsValue::from_i32(ia.wrapping_shl((ib as u32) & 0x1f));
                        Ok(None)
                    } else {
                        heap.bit_op_checked(self, 3, a, b).map(|res| {
                            self.regs[base + dst as usize] = res;
                            None
                        })
                    }
                }
                Instr::Shr { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    if let (Some(ia), Some(ib)) = (a.as_i32(), b.as_i32()) {
                        self.regs[base + dst as usize] =
                            JsValue::from_i32(ia.wrapping_shr((ib as u32) & 0x1f));
                        Ok(None)
                    } else {
                        heap.bit_op_checked(self, 4, a, b).map(|res| {
                            self.regs[base + dst as usize] = res;
                            None
                        })
                    }
                }
                Instr::Ushr { dst, lhs, rhs } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    heap.bit_op_checked(self, 5, a, b).map(|res| {
                        self.regs[base + dst as usize] = res;
                        None
                    })
                }
                Instr::Inc { reg } => {
                    let v = self.regs[base + reg as usize];
                    if v.is_i32() {
                        self.regs[base + reg as usize] = match v.as_i32_unchecked().checked_add(1) {
                            Some(n) => JsValue::from_i32(n),
                            None => JsValue::from_f64((v.as_i32_unchecked() as f64) + 1.0),
                        };
                        Ok(None)
                    } else if let Some(bid) = v.as_bigint_id() {
                        let next = heap.get_bigint(bid) + 1;
                        self.regs[base + reg as usize] =
                            JsValue::from_bigint_id(heap.alloc_bigint(next));
                        Ok(None)
                    } else {
                        heap.to_number_checked(self, v).map(|n| {
                            self.regs[base + reg as usize] = JsValue::from_f64(n + 1.0);
                            None
                        })
                    }
                }
                Instr::Dec { reg } => {
                    let v = self.regs[base + reg as usize];
                    if v.is_i32() {
                        self.regs[base + reg as usize] = match v.as_i32_unchecked().checked_sub(1) {
                            Some(n) => JsValue::from_i32(n),
                            None => JsValue::from_f64((v.as_i32_unchecked() as f64) - 1.0),
                        };
                        Ok(None)
                    } else if let Some(bid) = v.as_bigint_id() {
                        let next = heap.get_bigint(bid) - 1;
                        self.regs[base + reg as usize] =
                            JsValue::from_bigint_id(heap.alloc_bigint(next));
                        Ok(None)
                    } else {
                        heap.to_number_checked(self, v).map(|n| {
                            self.regs[base + reg as usize] = JsValue::from_f64(n - 1.0);
                            None
                        })
                    }
                }
                Instr::ToNumber { dst, src } => {
                    let v = self.regs[base + src as usize];
                    heap.to_number_checked(self, v).map(|n| {
                        self.regs[base + dst as usize] = JsValue::from_number(n);
                        None
                    })
                }
                Instr::ToString { dst, src } => {
                    let v = self.regs[base + src as usize];
                    heap.to_string_checked(self, v).map(|sid| {
                        self.regs[base + dst as usize] = JsValue::from_str_id(sid);
                        None
                    })
                }
                Instr::Not { dst, src } => {
                    let b = !heap.to_boolean(self.regs[base + src as usize]);
                    self.regs[base + dst as usize] = JsValue::from_bool(b);
                    Ok(None)
                }
                Instr::TypeOf { dst, src } => {
                    let tag = self.regs[base + src as usize].typeof_str();
                    let sid = heap.intern(tag);
                    self.regs[base + dst as usize] = JsValue::from_str_id(sid);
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
                    let b = heap.less_than(
                        self.regs[base + lhs as usize],
                        self.regs[base + rhs as usize],
                    );
                    self.regs[base + dst as usize] = JsValue::from_bool(b);
                    Ok(None)
                }
                Instr::Le { dst, lhs, rhs } => {
                    let b = heap.less_eq(
                        self.regs[base + lhs as usize],
                        self.regs[base + rhs as usize],
                    );
                    self.regs[base + dst as usize] = JsValue::from_bool(b);
                    Ok(None)
                }
                Instr::Gt { dst, lhs, rhs } => {
                    let b = heap.greater_than(
                        self.regs[base + lhs as usize],
                        self.regs[base + rhs as usize],
                    );
                    self.regs[base + dst as usize] = JsValue::from_bool(b);
                    Ok(None)
                }
                Instr::Ge { dst, lhs, rhs } => {
                    let b = heap.greater_eq(
                        self.regs[base + lhs as usize],
                        self.regs[base + rhs as usize],
                    );
                    self.regs[base + dst as usize] = JsValue::from_bool(b);
                    Ok(None)
                }
                Instr::In { dst, lhs, rhs } => {
                    let b = heap.has_property(
                        self.regs[base + rhs as usize],
                        self.regs[base + lhs as usize],
                    );
                    b.map(|res| {
                        self.regs[base + dst as usize] = JsValue::from_bool(res);
                        None
                    })
                }
                Instr::InstanceOf { dst, lhs, rhs } => {
                    let b = heap.instance_of(
                        self.regs[base + lhs as usize],
                        self.regs[base + rhs as usize],
                    );
                    b.map(|res| {
                        self.regs[base + dst as usize] = JsValue::from_bool(res);
                        None
                    })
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
                    let cond = if a.is_i32() && b.is_i32() {
                        a.as_i32_unchecked() < b.as_i32_unchecked()
                    } else {
                        heap.less_than(a, b)
                    };
                    if !cond {
                        self.frames[frame_idx].pc = target as usize;
                    }
                    Ok(None)
                }
                Instr::LeJumpFalse { lhs, rhs, target } => {
                    let a = self.regs[base + lhs as usize];
                    let b = self.regs[base + rhs as usize];
                    let cond = if a.is_i32() && b.is_i32() {
                        a.as_i32_unchecked() <= b.as_i32_unchecked()
                    } else {
                        heap.less_eq(a, b)
                    };
                    if !cond {
                        self.frames[frame_idx].pc = target as usize;
                    }
                    Ok(None)
                }
                Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                    let a = self.regs[base + lhs as usize];
                    let cond = if a.is_i32() {
                        a.as_i32_unchecked() < imm as i32
                    } else {
                        heap.less_than(a, JsValue::from_i32(imm as i32))
                    };
                    if !cond {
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
                Instr::ArraySpread { arr, src } => {
                    let src_val = self.regs[base + src as usize];
                    if let Some(dst_aid) = self.regs[base + arr as usize].as_arr_id() {
                        if let Some(src_aid) = src_val.as_arr_id() {
                            let items = heap.get_array(src_aid).elements.clone();
                            heap.get_array_mut(dst_aid)
                                .elements
                                .extend_from_slice(&items);
                        } else if let Some(sid) = src_val.as_str_id() {
                            let chars: Vec<String> =
                                heap.get_str(sid).chars().map(|c| c.to_string()).collect();
                            for c in chars {
                                let v = JsValue::from_str_id(heap.alloc_string(c));
                                heap.get_array_mut(dst_aid).elements.push(v);
                            }
                        } else if let Some(set_id) = src_val.as_set_id() {
                            let items: Vec<JsValue> = heap
                                .get_set(set_id)
                                .entries
                                .iter()
                                .flatten()
                                .copied()
                                .collect();
                            heap.get_array_mut(dst_aid)
                                .elements
                                .extend_from_slice(&items);
                        }
                        heap.sync_array_view(dst_aid);
                    }
                    Ok(None)
                }
                Instr::ObjectSpread { obj, src } => {
                    if let (Some(dst_oid), Some(src_oid)) = (
                        self.regs[base + obj as usize].as_obj_id(),
                        self.regs[base + src as usize].as_obj_id(),
                    ) {
                        let keys = heap.object_own_keys(src_oid);
                        for k in keys {
                            let v = heap.get_object_prop(src_oid, k);
                            heap.set_object_prop(dst_oid, k, v);
                        }
                    }
                    Ok(None)
                }
                Instr::GetProp { dst, obj, key, ic } => {
                    let target = self.regs[base + obj as usize];
                    let mut ic_val = self.prepared.ics[proto_id][ic as usize];
                    if let Some(oid) = target.as_obj_id()
                        && let Some(val) = heap.get_object_prop_ic_fast(oid, &ic_val)
                    {
                        self.regs[base + dst as usize] = val;
                        Ok(None)
                    } else {
                        let key_id = self.prepared.str_ids[key as usize];
                        let res = heap.get_property_ic_invoker(self, target, key_id, &mut ic_val);
                        self.prepared.ics[proto_id][ic as usize] = ic_val;
                        res.map(|v| {
                            self.regs[base + dst as usize] = v;
                            None
                        })
                    }
                }
                Instr::SetProp { obj, key, val, ic } => {
                    let target = self.regs[base + obj as usize];
                    let v = self.regs[base + val as usize];
                    let mut ic_val = self.prepared.ics[proto_id][ic as usize];
                    if let Some(oid) = target.as_obj_id()
                        && heap.set_object_prop_ic_fast(oid, v, &ic_val)
                    {
                        Ok(None)
                    } else {
                        let key_id = self.prepared.str_ids[key as usize];
                        let res =
                            heap.set_property_ic_invoker(self, target, key_id, v, &mut ic_val);
                        self.prepared.ics[proto_id][ic as usize] = ic_val;
                        res.map(|()| None)
                    }
                }
                Instr::GetElem { dst, obj, key } => {
                    let target = self.regs[base + obj as usize];
                    let k = self.regs[base + key as usize];
                    heap.get_element_invoker(self, target, k).map(|v| {
                        self.regs[base + dst as usize] = v;
                        None
                    })
                }
                Instr::SetElem { obj, key, val } => {
                    let target = self.regs[base + obj as usize];
                    let k = self.regs[base + key as usize];
                    let v = self.regs[base + val as usize];
                    heap.set_element_invoker(self, target, k, v).map(|()| None)
                }
                Instr::DeleteElem { dst, obj, key } => {
                    let target = self.regs[base + obj as usize];
                    let k = self.regs[base + key as usize];
                    let ok = heap.delete_element(target, k);
                    self.regs[base + dst as usize] = JsValue::from_bool(ok);
                    Ok(None)
                }
                Instr::ObjectKeys { dst, obj } => {
                    let target = self.regs[base + obj as usize];
                    let keys: Vec<JsValue> = if let Some(oid) = target.as_obj_id() {
                        heap.object_own_keys(oid)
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
                Instr::MakeClosure {
                    dst,
                    proto_id: child_id,
                } => {
                    let child = &self.prepared.module.functions[child_id as usize];
                    let mut upvalues = SmallVec::with_capacity(child.upvalues.len());
                    for uv in &child.upvalues {
                        let uid = if uv.is_local {
                            self.frames[frame_idx].local_cells[uv.index as usize]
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
                    let fid = heap.alloc_closure(JsClosure {
                        proto_id: child_id,
                        upvalues,
                        name: self.prepared.str_ids[child.name_str as usize],
                        arity: child.arity,
                        prototype: None,
                        bound_this,
                        is_arrow: child.is_arrow,
                        extra_props: None,
                    });
                    self.regs[base + dst as usize] = JsValue::from_func_id(fid);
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
                } => {
                    let recv = self.regs[base + obj as usize];
                    let mut ic_val = self.prepared.ics[proto_id][ic as usize];
                    let method_res = if let Some(oid) = recv.as_obj_id()
                        && let Some(val) = heap.get_object_prop_ic_fast(oid, &ic_val)
                    {
                        Ok(val)
                    } else {
                        let key_id = self.prepared.str_ids[key as usize];
                        let r = heap.get_property_ic_invoker(self, recv, key_id, &mut ic_val);
                        self.prepared.ics[proto_id][ic as usize] = ic_val;
                        r
                    };
                    match method_res {
                        Ok(method_val) => self
                            .dispatch_call_from_regs(
                                heap,
                                method_val,
                                recv,
                                base + args_start as usize,
                                argc as usize,
                                base + dst as usize,
                                None,
                            )
                            .map(|()| None),
                        Err(e) => Err(e),
                    }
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
                Instr::Construct {
                    dst,
                    callee,
                    args_start,
                    argc,
                } => {
                    let callee_val = self.regs[base + callee as usize];
                    if let Some(fid) = callee_val.as_func_id() {
                        let proto_obj = heap.closure_prototype(fid);
                        let inst = heap.alloc_object_with_proto(Some(proto_obj));
                        self.dispatch_call_from_regs(
                            heap,
                            callee_val,
                            JsValue::from_obj_id(inst),
                            base + args_start as usize,
                            argc as usize,
                            base + dst as usize,
                            Some(inst),
                        )
                        .map(|()| None)
                    } else if let Some(oid) = callee_val.as_obj_id()
                        && {
                            let no_ctor = heap.intern("__no_construct__");
                            heap.get_object_prop(oid, no_ctor).as_bool() == Some(true)
                        }
                    {
                        Err(JsError::type_error("Target is not a constructor"))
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
                        .map(|()| None)
                    }
                }
                Instr::Return { val } => {
                    let mut ret_val = self.regs[base + val as usize];
                    let finished = self.frames.pop().unwrap();
                    self.regs.truncate(finished.base);
                    if let Some(inst) = finished.construct_obj
                        && !ret_val.is_object_like()
                    {
                        ret_val = JsValue::from_obj_id(inst);
                    }
                    if self.frames.len() <= min_depth {
                        Ok(Some(ret_val))
                    } else {
                        if let Some(dst_idx) = finished.ret_dst {
                            self.regs[dst_idx] = ret_val;
                        }
                        Ok(None)
                    }
                }
                Instr::Throw { val } => Err(JsError::Thrown(self.regs[base + val as usize])),
                Instr::Nop => Ok(None),
            };

            match step_res {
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
            let args: SmallVec<[JsValue; 8]> = self.regs[args_start..args_start + argc]
                .iter()
                .copied()
                .collect();
            let res = func(heap, self, this_val, &args)?;
            self.regs[dst_idx] = res;
            return Ok(());
        }
        if let Some(oid) = callee_val.as_obj_id() {
            let call_fn = heap.get_object_prop(oid, self.prepared.call_key);
            if let Some(nid) = call_fn.as_native_fn_id() {
                let func = heap.native_fn(nid).func;
                let args: SmallVec<[JsValue; 8]> = self.regs[args_start..args_start + argc]
                    .iter()
                    .copied()
                    .collect();
                let res = func(heap, self, this_val, &args)?;
                self.regs[dst_idx] = res;
                return Ok(());
            }
        }
        Err(JsError::type_error(format!(
            "{} is not a function",
            heap.value_to_string(callee_val)
        )))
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
                .rev()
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

    fn maybe_gc(&self, heap: &mut Heap) {
        let mut roots = Vec::with_capacity(self.regs.len() + self.frames.len() * 4);
        roots.extend_from_slice(&self.regs);
        roots.extend_from_slice(&self.prepared.consts);
        for f in &self.frames {
            roots.push(f.this_val);
            if let Some(cid) = f.closure_id {
                roots.push(JsValue::from_func_id(cid));
            }
            if let Some(oid) = f.construct_obj {
                roots.push(JsValue::from_obj_id(oid));
            }
            for &uid in &f.local_cells {
                roots.push(heap.get_upvalue(uid));
            }
        }
        heap.collect_garbage(&roots);
    }
}

impl JsInvoker for Vm {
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
}
