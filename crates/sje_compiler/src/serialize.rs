//! Compact deterministic binary serialization for `.sjec` AOT bytecode modules.

use crate::ir::{
    CompiledModule, ConstValue, ExceptionHandler, FunctionProto, Instr, ModuleDep, ReturnHandler,
    UpvalueDesc,
};

const MAGIC: &[u8; 4] = b"SJEC";
const FORMAT_VERSION: u32 = 1;

/// Serializes a compiled module into the `.sjec` binary format.
pub fn encode_module(module: &CompiledModule) -> Vec<u8> {
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(MAGIC);
    write_u32(&mut out, FORMAT_VERSION);

    // String pool
    write_u32(&mut out, module.strings.len() as u32);
    for s in &module.strings {
        let bytes = s.as_bytes();
        write_u32(&mut out, bytes.len() as u32);
        out.extend_from_slice(bytes);
    }

    // Constant pool
    write_u32(&mut out, module.constants.len() as u32);
    for c in &module.constants {
        match *c {
            ConstValue::Int(v) => {
                out.push(0);
                write_i32(&mut out, v);
            }
            ConstValue::Float(v) => {
                out.push(1);
                out.extend_from_slice(&v.to_le_bytes());
            }
            ConstValue::Str(idx) => {
                out.push(2);
                write_u32(&mut out, idx);
            }
            ConstValue::Bool(b) => {
                out.push(3);
                out.push(b as u8);
            }
            ConstValue::Null => out.push(4),
            ConstValue::Undefined => out.push(5),
            ConstValue::BigInt(idx) => {
                out.push(6);
                write_u32(&mut out, idx);
            }
        }
    }

    // Functions
    write_u32(&mut out, module.functions.len() as u32);
    for func in &module.functions {
        encode_function(&mut out, func);
    }

    // Tagged template sites
    write_u32(&mut out, module.template_sites.len() as u32);
    for (cooked, raw) in &module.template_sites {
        write_u32(&mut out, cooked.len() as u32);
        for &idx in cooked {
            write_u32(&mut out, idx);
        }
        write_u32(&mut out, raw.len() as u32);
        for &idx in raw {
            write_u32(&mut out, idx);
        }
    }

    // Static ES module dependencies
    write_u32(&mut out, module.module_deps.len() as u32);
    for dep in &module.module_deps {
        write_u32(&mut out, dep.spec);
        out.push(dep.is_json as u8);
    }

    out
}

/// Deserializes a `.sjec` binary artifact back into a `CompiledModule`.
pub fn decode_module(bytes: &[u8]) -> Result<CompiledModule, String> {
    let mut cur = Reader { bytes, pos: 0 };
    if cur.read_bytes(4)? != MAGIC {
        return Err("invalid .sjec magic header".to_owned());
    }
    let version = cur.read_u32()?;
    if version != FORMAT_VERSION {
        return Err(format!("unsupported .sjec format version {version}"));
    }

    let str_count = cur.read_u32()? as usize;
    let mut strings = Vec::with_capacity(str_count);
    for _ in 0..str_count {
        let len = cur.read_u32()? as usize;
        let slice = cur.read_bytes(len)?;
        let s = std::str::from_utf8(slice)
            .map_err(|_| "invalid UTF-8 in .sjec string pool".to_owned())?
            .to_owned();
        strings.push(s);
    }

    let const_count = cur.read_u32()? as usize;
    let mut constants = Vec::with_capacity(const_count);
    for _ in 0..const_count {
        let tag = cur.read_u8()?;
        let val = match tag {
            0 => ConstValue::Int(cur.read_i32()?),
            1 => ConstValue::Float(f64::from_le_bytes(cur.read_bytes(8)?.try_into().unwrap())),
            2 => ConstValue::Str(cur.read_u32()?),
            3 => ConstValue::Bool(cur.read_u8()? != 0),
            4 => ConstValue::Null,
            5 => ConstValue::Undefined,
            6 => ConstValue::BigInt(cur.read_u32()?),
            _ => return Err(format!("unknown constant tag {tag}")),
        };
        constants.push(val);
    }

    let fn_count = cur.read_u32()? as usize;
    let mut functions = Vec::with_capacity(fn_count);
    for _ in 0..fn_count {
        functions.push(decode_function(&mut cur)?);
    }

    let site_count = cur.read_u32()? as usize;
    let mut template_sites = Vec::with_capacity(site_count);
    for _ in 0..site_count {
        let cooked_len = cur.read_u32()? as usize;
        let mut cooked = Vec::with_capacity(cooked_len);
        for _ in 0..cooked_len {
            cooked.push(cur.read_u32()?);
        }
        let raw_len = cur.read_u32()? as usize;
        let mut raw = Vec::with_capacity(raw_len);
        for _ in 0..raw_len {
            raw.push(cur.read_u32()?);
        }
        template_sites.push((cooked, raw));
    }

    let dep_count = cur.read_u32()? as usize;
    let mut module_deps = Vec::with_capacity(dep_count);
    for _ in 0..dep_count {
        let spec = cur.read_u32()?;
        let is_json = cur.read_u8()? != 0;
        module_deps.push(ModuleDep { spec, is_json });
    }

    Ok(CompiledModule {
        strings,
        constants,
        functions,
        template_sites,
        module_deps,
    })
}

fn encode_function(out: &mut Vec<u8>, f: &FunctionProto) {
    write_u32(out, f.name_str);
    write_u16(out, f.arity);
    out.push(f.has_rest as u8);
    out.push(f.is_arrow as u8);
    out.push(f.is_generator as u8);
    out.push(f.is_async as u8);
    out.push(f.uses_arguments as u8);
    write_u16(out, f.num_regs);
    write_u16(out, f.num_local_cells);
    write_u32(out, f.ic_count);

    write_u32(out, f.captured_params.len() as u32);
    for &(param, cell) in &f.captured_params {
        write_u16(out, param);
        write_u16(out, cell);
    }

    write_u32(out, f.upvalues.len() as u32);
    for uv in &f.upvalues {
        out.push(uv.is_local as u8);
        write_u16(out, uv.index);
    }

    write_u32(out, f.handlers.len() as u32);
    for h in &f.handlers {
        write_u32(out, h.try_start);
        write_u32(out, h.try_end);
        write_u32(out, h.catch_pc);
        write_u16(out, h.catch_reg);
    }

    write_u32(out, f.return_handlers.len() as u32);
    for rh in &f.return_handlers {
        write_u32(out, rh.try_start);
        write_u32(out, rh.try_end);
        write_u32(out, rh.handler_pc);
        write_u16(out, rh.ret_reg);
    }

    write_u32(out, f.code.len() as u32);
    for instr in &f.code {
        encode_instr(out, *instr);
    }
}

fn decode_function(cur: &mut Reader<'_>) -> Result<FunctionProto, String> {
    let name_str = cur.read_u32()?;
    let arity = cur.read_u16()?;
    let has_rest = cur.read_u8()? != 0;
    let is_arrow = cur.read_u8()? != 0;
    let is_generator = cur.read_u8()? != 0;
    let is_async = cur.read_u8()? != 0;
    let uses_arguments = cur.read_u8()? != 0;
    let num_regs = cur.read_u16()?;
    let num_local_cells = cur.read_u16()?;
    let ic_count = cur.read_u32()?;

    let cp_len = cur.read_u32()? as usize;
    let mut captured_params = Vec::with_capacity(cp_len);
    for _ in 0..cp_len {
        captured_params.push((cur.read_u16()?, cur.read_u16()?));
    }

    let uv_len = cur.read_u32()? as usize;
    let mut upvalues = Vec::with_capacity(uv_len);
    for _ in 0..uv_len {
        upvalues.push(UpvalueDesc {
            is_local: cur.read_u8()? != 0,
            index: cur.read_u16()?,
        });
    }

    let h_len = cur.read_u32()? as usize;
    let mut handlers = Vec::with_capacity(h_len);
    for _ in 0..h_len {
        handlers.push(ExceptionHandler {
            try_start: cur.read_u32()?,
            try_end: cur.read_u32()?,
            catch_pc: cur.read_u32()?,
            catch_reg: cur.read_u16()?,
        });
    }

    let rh_len = cur.read_u32()? as usize;
    let mut return_handlers = Vec::with_capacity(rh_len);
    for _ in 0..rh_len {
        return_handlers.push(ReturnHandler {
            try_start: cur.read_u32()?,
            try_end: cur.read_u32()?,
            handler_pc: cur.read_u32()?,
            ret_reg: cur.read_u16()?,
        });
    }

    let code_len = cur.read_u32()? as usize;
    let mut code = Vec::with_capacity(code_len);
    for _ in 0..code_len {
        code.push(decode_instr(cur)?);
    }

    Ok(FunctionProto {
        name_str,
        arity,
        has_rest,
        is_arrow,
        is_generator,
        is_async,
        uses_arguments,
        num_regs,
        num_local_cells,
        captured_params,
        upvalues,
        ic_count,
        handlers,
        return_handlers,
        code,
    })
}

#[inline(always)]
fn encode_instr(out: &mut Vec<u8>, instr: Instr) {
    match instr {
        Instr::LoadConst { dst, idx } => {
            out.push(0);
            write_u16(out, dst);
            write_u32(out, idx);
        }
        Instr::LoadInt { dst, imm } => {
            out.push(1);
            write_u16(out, dst);
            write_i32(out, imm);
        }
        Instr::LoadUndef { dst } => {
            out.push(2);
            write_u16(out, dst);
        }
        Instr::LoadNull { dst } => {
            out.push(3);
            write_u16(out, dst);
        }
        Instr::LoadTrue { dst } => {
            out.push(4);
            write_u16(out, dst);
        }
        Instr::LoadFalse { dst } => {
            out.push(5);
            write_u16(out, dst);
        }
        Instr::LoadThis { dst } => {
            out.push(6);
            write_u16(out, dst);
        }
        Instr::Move { dst, src } => {
            out.push(7);
            write_u16(out, dst);
            write_u16(out, src);
        }
        Instr::GetGlobal { dst, name } => {
            out.push(8);
            write_u16(out, dst);
            write_u32(out, name);
        }
        Instr::SetGlobal { name, src } => {
            out.push(9);
            write_u32(out, name);
            write_u16(out, src);
        }
        Instr::GetUpval { dst, idx } => {
            out.push(10);
            write_u16(out, dst);
            write_u16(out, idx);
        }
        Instr::SetUpval { idx, src } => {
            out.push(11);
            write_u16(out, idx);
            write_u16(out, src);
        }
        Instr::GetLocalCell { dst, slot } => {
            out.push(12);
            write_u16(out, dst);
            write_u16(out, slot);
        }
        Instr::SetLocalCell { slot, src } => {
            out.push(13);
            write_u16(out, slot);
            write_u16(out, src);
        }
        Instr::Add { dst, lhs, rhs } => write_rrr(out, 14, dst, lhs, rhs),
        Instr::AddIntImm { dst, lhs, imm } => {
            out.push(15);
            write_u16(out, dst);
            write_u16(out, lhs);
            write_i16(out, imm);
        }
        Instr::Sub { dst, lhs, rhs } => write_rrr(out, 16, dst, lhs, rhs),
        Instr::SubIntImm { dst, lhs, imm } => {
            out.push(17);
            write_u16(out, dst);
            write_u16(out, lhs);
            write_i16(out, imm);
        }
        Instr::Mul { dst, lhs, rhs } => write_rrr(out, 18, dst, lhs, rhs),
        Instr::Div { dst, lhs, rhs } => write_rrr(out, 19, dst, lhs, rhs),
        Instr::Rem { dst, lhs, rhs } => write_rrr(out, 20, dst, lhs, rhs),
        Instr::Pow { dst, lhs, rhs } => write_rrr(out, 21, dst, lhs, rhs),
        Instr::Neg { dst, src } => write_rr(out, 22, dst, src),
        Instr::BitNot { dst, src } => write_rr(out, 23, dst, src),
        Instr::BitAnd { dst, lhs, rhs } => write_rrr(out, 24, dst, lhs, rhs),
        Instr::BitOr { dst, lhs, rhs } => write_rrr(out, 25, dst, lhs, rhs),
        Instr::BitXor { dst, lhs, rhs } => write_rrr(out, 26, dst, lhs, rhs),
        Instr::Shl { dst, lhs, rhs } => write_rrr(out, 27, dst, lhs, rhs),
        Instr::Shr { dst, lhs, rhs } => write_rrr(out, 28, dst, lhs, rhs),
        Instr::Ushr { dst, lhs, rhs } => write_rrr(out, 29, dst, lhs, rhs),
        Instr::Inc { reg } => {
            out.push(30);
            write_u16(out, reg);
        }
        Instr::Dec { reg } => {
            out.push(31);
            write_u16(out, reg);
        }
        Instr::ToNumber { dst, src } => write_rr(out, 32, dst, src),
        Instr::Not { dst, src } => write_rr(out, 33, dst, src),
        Instr::TypeOf { dst, src } => write_rr(out, 34, dst, src),
        Instr::StrictEq { dst, lhs, rhs } => write_rrr(out, 35, dst, lhs, rhs),
        Instr::StrictNe { dst, lhs, rhs } => write_rrr(out, 36, dst, lhs, rhs),
        Instr::Eq { dst, lhs, rhs } => write_rrr(out, 37, dst, lhs, rhs),
        Instr::Ne { dst, lhs, rhs } => write_rrr(out, 38, dst, lhs, rhs),
        Instr::Lt { dst, lhs, rhs } => write_rrr(out, 39, dst, lhs, rhs),
        Instr::Le { dst, lhs, rhs } => write_rrr(out, 40, dst, lhs, rhs),
        Instr::Gt { dst, lhs, rhs } => write_rrr(out, 41, dst, lhs, rhs),
        Instr::Ge { dst, lhs, rhs } => write_rrr(out, 42, dst, lhs, rhs),
        Instr::In { dst, lhs, rhs } => write_rrr(out, 43, dst, lhs, rhs),
        Instr::InstanceOf { dst, lhs, rhs } => write_rrr(out, 44, dst, lhs, rhs),
        Instr::Jump { target } => {
            out.push(45);
            write_u32(out, target);
        }
        Instr::JumpIfFalse { cond, target } => {
            out.push(46);
            write_u16(out, cond);
            write_u32(out, target);
        }
        Instr::JumpIfTrue { cond, target } => {
            out.push(47);
            write_u16(out, cond);
            write_u32(out, target);
        }
        Instr::JumpIfNullish { val, target } => {
            out.push(48);
            write_u16(out, val);
            write_u32(out, target);
        }
        Instr::JumpIfNotNullish { val, target } => {
            out.push(49);
            write_u16(out, val);
            write_u32(out, target);
        }
        Instr::LtJumpFalse { lhs, rhs, target } => {
            out.push(50);
            write_u16(out, lhs);
            write_u16(out, rhs);
            write_u32(out, target);
        }
        Instr::LeJumpFalse { lhs, rhs, target } => {
            out.push(51);
            write_u16(out, lhs);
            write_u16(out, rhs);
            write_u32(out, target);
        }
        Instr::LtIntImmJumpFalse { lhs, imm, target } => {
            out.push(52);
            write_u16(out, lhs);
            write_i16(out, imm);
            write_u32(out, target);
        }
        Instr::NewObject { dst, cap } => write_rr(out, 53, dst, cap),
        Instr::NewArray { dst, start, count } => write_rrr(out, 54, dst, start, count),
        Instr::ArrayPush { arr, val } => write_rr(out, 55, arr, val),
        Instr::ArraySpread { arr, src } => write_rr(out, 56, arr, src),
        Instr::ObjectSpread { obj, src } => write_rr(out, 57, obj, src),
        Instr::GetProp { dst, obj, key, ic } => {
            out.push(58);
            write_u16(out, dst);
            write_u16(out, obj);
            write_u32(out, key);
            write_u32(out, ic);
        }
        Instr::SetProp { obj, key, val, ic } => {
            out.push(59);
            write_u16(out, obj);
            write_u32(out, key);
            write_u16(out, val);
            write_u32(out, ic);
        }
        Instr::GetElem { dst, obj, key } => write_rrr(out, 60, dst, obj, key),
        Instr::SetElem { obj, key, val } => write_rrr(out, 61, obj, key, val),
        Instr::DeleteElem { dst, obj, key } => write_rrr(out, 62, dst, obj, key),
        Instr::ObjectKeys { dst, obj } => write_rr(out, 63, dst, obj),
        Instr::SetProto { obj, proto } => write_rr(out, 64, obj, proto),
        Instr::DefineAccessor {
            obj,
            key,
            func,
            is_setter,
        } => {
            out.push(74);
            write_u16(out, obj);
            write_u16(out, key);
            write_u16(out, func);
            out.push(u8::from(is_setter));
        }
        Instr::ToString { dst, src } => write_rr(out, 75, dst, src),
        Instr::GetGlobalOrUndef { dst, name } => {
            out.push(76);
            write_u16(out, dst);
            write_u32(out, name);
        }
        Instr::ReboxLocalCell { slot } => {
            out.push(77);
            write_u16(out, slot);
        }
        Instr::LoadNewTarget { dst } => {
            out.push(78);
            write_u16(out, dst);
        }
        Instr::LoadArguments { dst } => {
            out.push(79);
            write_u16(out, dst);
        }
        Instr::FreezeObject { obj } => {
            out.push(80);
            write_u16(out, obj);
        }
        Instr::SetHomeObject { func, home } => write_rr(out, 81, func, home),
        Instr::SetSuperCtor { func, super_ctor } => write_rr(out, 82, func, super_ctor),
        Instr::SetFieldInit { func, init_fn } => write_rr(out, 83, func, init_fn),
        Instr::SuperCall {
            dst,
            args_start,
            argc,
        } => write_rrr(out, 84, dst, args_start, argc),
        Instr::GetSuperProp { dst, key } => {
            out.push(85);
            write_u16(out, dst);
            write_u32(out, key);
        }
        Instr::GetSuperElem { dst, key } => write_rr(out, 86, dst, key),
        Instr::DefinePrivate {
            obj,
            brand,
            slot_id,
            val,
            kind,
        } => {
            out.push(87);
            write_u16(out, obj);
            write_u16(out, brand);
            write_u32(out, slot_id);
            write_u16(out, val);
            out.push(kind);
        }
        Instr::GetPrivate {
            dst,
            obj,
            brand,
            slot_id,
        } => {
            out.push(88);
            write_u16(out, dst);
            write_u16(out, obj);
            write_u16(out, brand);
            write_u32(out, slot_id);
        }
        Instr::SetPrivate {
            obj,
            brand,
            slot_id,
            val,
        } => {
            out.push(89);
            write_u16(out, obj);
            write_u16(out, brand);
            write_u32(out, slot_id);
            write_u16(out, val);
        }
        Instr::HasPrivate {
            dst,
            obj,
            brand,
            slot_id,
        } => {
            out.push(90);
            write_u16(out, dst);
            write_u16(out, obj);
            write_u16(out, brand);
            write_u32(out, slot_id);
        }
        Instr::PushWith { obj } => {
            out.push(91);
            write_u16(out, obj);
        }
        Instr::PopWith => out.push(92),
        Instr::GetWithVar {
            dst,
            name,
            limit,
            has_lexical,
        } => {
            out.push(93);
            write_u16(out, dst);
            write_u32(out, name);
            write_u16(out, limit);
            out.push(u8::from(has_lexical));
        }
        Instr::SetWithVar {
            handled,
            name,
            src,
            limit,
        } => {
            out.push(94);
            write_u16(out, handled);
            write_u32(out, name);
            write_u16(out, src);
            write_u16(out, limit);
        }
        Instr::Dispose { reg, is_async } => {
            out.push(95);
            write_u16(out, reg);
            out.push(u8::from(is_async));
        }
        Instr::ThrowTypeError { msg } => {
            out.push(96);
            write_u32(out, msg);
        }
        Instr::CallWithThis {
            dst,
            callee,
            this_reg,
            args_start,
            argc,
        } => {
            out.push(97);
            write_u16(out, dst);
            write_u16(out, callee);
            write_u16(out, this_reg);
            write_u16(out, args_start);
            write_u16(out, argc);
        }
        Instr::MakeClosure { dst, proto_id } => {
            out.push(65);
            write_u16(out, dst);
            write_u32(out, proto_id);
        }
        Instr::Call {
            dst,
            callee,
            args_start,
            argc,
        } => {
            out.push(66);
            write_u16(out, dst);
            write_u16(out, callee);
            write_u16(out, args_start);
            write_u16(out, argc);
        }
        Instr::CallMethod {
            dst,
            obj,
            key,
            args_start,
            argc,
            ic,
        } => {
            out.push(67);
            write_u16(out, dst);
            write_u16(out, obj);
            write_u32(out, key);
            write_u16(out, args_start);
            write_u16(out, argc);
            write_u32(out, ic);
        }
        Instr::CallKnown {
            dst,
            proto_id,
            args_start,
            argc,
        } => {
            out.push(68);
            write_u16(out, dst);
            write_u32(out, proto_id);
            write_u16(out, args_start);
            write_u16(out, argc);
        }
        Instr::CallSpread {
            dst,
            callee,
            this_reg,
            args_arr,
        } => {
            out.push(69);
            write_u16(out, dst);
            write_u16(out, callee);
            write_u16(out, this_reg);
            write_u16(out, args_arr);
        }
        Instr::Construct {
            dst,
            callee,
            args_start,
            argc,
        } => {
            out.push(70);
            write_u16(out, dst);
            write_u16(out, callee);
            write_u16(out, args_start);
            write_u16(out, argc);
        }
        Instr::Return { val } => {
            out.push(71);
            write_u16(out, val);
        }
        Instr::Throw { val } => {
            out.push(72);
            write_u16(out, val);
        }
        Instr::GetIterator { dst, src, is_async } => {
            out.push(98);
            write_u16(out, dst);
            write_u16(out, src);
            out.push(is_async as u8);
        }
        Instr::IterStep {
            dst_val,
            dst_done,
            iter,
        } => write_rrr(out, 99, dst_val, dst_done, iter),
        Instr::IterClose { iter } => {
            out.push(100);
            write_u16(out, iter);
        }
        Instr::Yield { dst, val } => write_rr(out, 101, dst, val),
        Instr::Await { dst, val } => write_rr(out, 102, dst, val),
        Instr::NewRegExp {
            dst,
            pattern,
            flags,
        } => {
            out.push(103);
            write_u16(out, dst);
            write_u32(out, pattern);
            write_u32(out, flags);
        }
        Instr::ImportModule { dst, spec, is_json } => {
            out.push(104);
            write_u16(out, dst);
            write_u32(out, spec);
            out.push(is_json as u8);
        }
        Instr::DynamicImport { dst, spec, opts } => write_rrr(out, 105, dst, spec, opts),
        Instr::LoadImportMeta { dst } => {
            out.push(106);
            write_u16(out, dst);
        }
        Instr::ExportBinding { name, val } => {
            out.push(107);
            write_u32(out, name);
            write_u16(out, val);
        }
        Instr::ExportStar { ns } => {
            out.push(108);
            write_u16(out, ns);
        }
        Instr::ReexportBinding { name, ns, src_name } => {
            out.push(109);
            write_u32(out, name);
            write_u16(out, ns);
            write_u32(out, src_name);
        }
        Instr::DefineOwnProp { obj, key, val } => {
            out.push(110);
            write_u16(out, obj);
            write_u32(out, key);
            write_u16(out, val);
        }
        Instr::DefineDataProp { obj, key, val } => {
            write_rrr(out, 111, obj, key, val);
        }
        Instr::ToPropKey { dst, src } => write_rr(out, 112, dst, src),
        Instr::AllocPrivateBrand { dst } => {
            out.push(113);
            write_u16(out, dst);
        }
        Instr::GetTemplateObject { dst, site_id } => {
            out.push(114);
            write_u16(out, dst);
            write_u32(out, site_id);
        }
        Instr::MakeSuppressedError {
            dst,
            error,
            suppressed,
        } => {
            out.push(115);
            write_u16(out, dst);
            write_u16(out, error);
            write_u16(out, suppressed);
        }
        Instr::Nop => out.push(73),
    }
}

fn decode_instr(cur: &mut Reader<'_>) -> Result<Instr, String> {
    let op = cur.read_u8()?;
    Ok(match op {
        0 => Instr::LoadConst {
            dst: cur.read_u16()?,
            idx: cur.read_u32()?,
        },
        1 => Instr::LoadInt {
            dst: cur.read_u16()?,
            imm: cur.read_i32()?,
        },
        2 => Instr::LoadUndef {
            dst: cur.read_u16()?,
        },
        3 => Instr::LoadNull {
            dst: cur.read_u16()?,
        },
        4 => Instr::LoadTrue {
            dst: cur.read_u16()?,
        },
        5 => Instr::LoadFalse {
            dst: cur.read_u16()?,
        },
        6 => Instr::LoadThis {
            dst: cur.read_u16()?,
        },
        7 => Instr::Move {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        8 => Instr::GetGlobal {
            dst: cur.read_u16()?,
            name: cur.read_u32()?,
        },
        9 => Instr::SetGlobal {
            name: cur.read_u32()?,
            src: cur.read_u16()?,
        },
        10 => Instr::GetUpval {
            dst: cur.read_u16()?,
            idx: cur.read_u16()?,
        },
        11 => Instr::SetUpval {
            idx: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        12 => Instr::GetLocalCell {
            dst: cur.read_u16()?,
            slot: cur.read_u16()?,
        },
        13 => Instr::SetLocalCell {
            slot: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        14 => Instr::Add {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        15 => Instr::AddIntImm {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            imm: cur.read_i16()?,
        },
        16 => Instr::Sub {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        17 => Instr::SubIntImm {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            imm: cur.read_i16()?,
        },
        18 => Instr::Mul {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        19 => Instr::Div {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        20 => Instr::Rem {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        21 => Instr::Pow {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        22 => Instr::Neg {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        23 => Instr::BitNot {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        24 => Instr::BitAnd {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        25 => Instr::BitOr {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        26 => Instr::BitXor {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        27 => Instr::Shl {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        28 => Instr::Shr {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        29 => Instr::Ushr {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        30 => Instr::Inc {
            reg: cur.read_u16()?,
        },
        31 => Instr::Dec {
            reg: cur.read_u16()?,
        },
        32 => Instr::ToNumber {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        33 => Instr::Not {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        34 => Instr::TypeOf {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        35 => Instr::StrictEq {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        36 => Instr::StrictNe {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        37 => Instr::Eq {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        38 => Instr::Ne {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        39 => Instr::Lt {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        40 => Instr::Le {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        41 => Instr::Gt {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        42 => Instr::Ge {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        43 => Instr::In {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        44 => Instr::InstanceOf {
            dst: cur.read_u16()?,
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
        },
        45 => Instr::Jump {
            target: cur.read_u32()?,
        },
        46 => Instr::JumpIfFalse {
            cond: cur.read_u16()?,
            target: cur.read_u32()?,
        },
        47 => Instr::JumpIfTrue {
            cond: cur.read_u16()?,
            target: cur.read_u32()?,
        },
        48 => Instr::JumpIfNullish {
            val: cur.read_u16()?,
            target: cur.read_u32()?,
        },
        49 => Instr::JumpIfNotNullish {
            val: cur.read_u16()?,
            target: cur.read_u32()?,
        },
        50 => Instr::LtJumpFalse {
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
            target: cur.read_u32()?,
        },
        51 => Instr::LeJumpFalse {
            lhs: cur.read_u16()?,
            rhs: cur.read_u16()?,
            target: cur.read_u32()?,
        },
        52 => Instr::LtIntImmJumpFalse {
            lhs: cur.read_u16()?,
            imm: cur.read_i16()?,
            target: cur.read_u32()?,
        },
        53 => Instr::NewObject {
            dst: cur.read_u16()?,
            cap: cur.read_u16()?,
        },
        54 => Instr::NewArray {
            dst: cur.read_u16()?,
            start: cur.read_u16()?,
            count: cur.read_u16()?,
        },
        55 => Instr::ArrayPush {
            arr: cur.read_u16()?,
            val: cur.read_u16()?,
        },
        56 => Instr::ArraySpread {
            arr: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        57 => Instr::ObjectSpread {
            obj: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        58 => Instr::GetProp {
            dst: cur.read_u16()?,
            obj: cur.read_u16()?,
            key: cur.read_u32()?,
            ic: cur.read_u32()?,
        },
        59 => Instr::SetProp {
            obj: cur.read_u16()?,
            key: cur.read_u32()?,
            val: cur.read_u16()?,
            ic: cur.read_u32()?,
        },
        60 => Instr::GetElem {
            dst: cur.read_u16()?,
            obj: cur.read_u16()?,
            key: cur.read_u16()?,
        },
        61 => Instr::SetElem {
            obj: cur.read_u16()?,
            key: cur.read_u16()?,
            val: cur.read_u16()?,
        },
        62 => Instr::DeleteElem {
            dst: cur.read_u16()?,
            obj: cur.read_u16()?,
            key: cur.read_u16()?,
        },
        63 => Instr::ObjectKeys {
            dst: cur.read_u16()?,
            obj: cur.read_u16()?,
        },
        64 => Instr::SetProto {
            obj: cur.read_u16()?,
            proto: cur.read_u16()?,
        },
        65 => Instr::MakeClosure {
            dst: cur.read_u16()?,
            proto_id: cur.read_u32()?,
        },
        66 => Instr::Call {
            dst: cur.read_u16()?,
            callee: cur.read_u16()?,
            args_start: cur.read_u16()?,
            argc: cur.read_u16()?,
        },
        67 => Instr::CallMethod {
            dst: cur.read_u16()?,
            obj: cur.read_u16()?,
            key: cur.read_u32()?,
            args_start: cur.read_u16()?,
            argc: cur.read_u16()?,
            ic: cur.read_u32()?,
        },
        68 => Instr::CallKnown {
            dst: cur.read_u16()?,
            proto_id: cur.read_u32()?,
            args_start: cur.read_u16()?,
            argc: cur.read_u16()?,
        },
        69 => Instr::CallSpread {
            dst: cur.read_u16()?,
            callee: cur.read_u16()?,
            this_reg: cur.read_u16()?,
            args_arr: cur.read_u16()?,
        },
        70 => Instr::Construct {
            dst: cur.read_u16()?,
            callee: cur.read_u16()?,
            args_start: cur.read_u16()?,
            argc: cur.read_u16()?,
        },
        71 => Instr::Return {
            val: cur.read_u16()?,
        },
        72 => Instr::Throw {
            val: cur.read_u16()?,
        },
        73 => Instr::Nop,
        74 => Instr::DefineAccessor {
            obj: cur.read_u16()?,
            key: cur.read_u16()?,
            func: cur.read_u16()?,
            is_setter: cur.read_u8()? != 0,
        },
        75 => Instr::ToString {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        76 => Instr::GetGlobalOrUndef {
            dst: cur.read_u16()?,
            name: cur.read_u32()?,
        },
        77 => Instr::ReboxLocalCell {
            slot: cur.read_u16()?,
        },
        78 => Instr::LoadNewTarget {
            dst: cur.read_u16()?,
        },
        79 => Instr::LoadArguments {
            dst: cur.read_u16()?,
        },
        80 => Instr::FreezeObject {
            obj: cur.read_u16()?,
        },
        81 => Instr::SetHomeObject {
            func: cur.read_u16()?,
            home: cur.read_u16()?,
        },
        82 => Instr::SetSuperCtor {
            func: cur.read_u16()?,
            super_ctor: cur.read_u16()?,
        },
        83 => Instr::SetFieldInit {
            func: cur.read_u16()?,
            init_fn: cur.read_u16()?,
        },
        84 => Instr::SuperCall {
            dst: cur.read_u16()?,
            args_start: cur.read_u16()?,
            argc: cur.read_u16()?,
        },
        85 => Instr::GetSuperProp {
            dst: cur.read_u16()?,
            key: cur.read_u32()?,
        },
        86 => Instr::GetSuperElem {
            dst: cur.read_u16()?,
            key: cur.read_u16()?,
        },
        87 => Instr::DefinePrivate {
            obj: cur.read_u16()?,
            brand: cur.read_u16()?,
            slot_id: cur.read_u32()?,
            val: cur.read_u16()?,
            kind: cur.read_u8()?,
        },
        88 => Instr::GetPrivate {
            dst: cur.read_u16()?,
            obj: cur.read_u16()?,
            brand: cur.read_u16()?,
            slot_id: cur.read_u32()?,
        },
        89 => Instr::SetPrivate {
            obj: cur.read_u16()?,
            brand: cur.read_u16()?,
            slot_id: cur.read_u32()?,
            val: cur.read_u16()?,
        },
        90 => Instr::HasPrivate {
            dst: cur.read_u16()?,
            obj: cur.read_u16()?,
            brand: cur.read_u16()?,
            slot_id: cur.read_u32()?,
        },
        91 => Instr::PushWith {
            obj: cur.read_u16()?,
        },
        92 => Instr::PopWith,
        93 => Instr::GetWithVar {
            dst: cur.read_u16()?,
            name: cur.read_u32()?,
            limit: cur.read_u16()?,
            has_lexical: cur.read_u8()? != 0,
        },
        94 => Instr::SetWithVar {
            handled: cur.read_u16()?,
            name: cur.read_u32()?,
            src: cur.read_u16()?,
            limit: cur.read_u16()?,
        },
        95 => Instr::Dispose {
            reg: cur.read_u16()?,
            is_async: cur.read_u8()? != 0,
        },
        96 => Instr::ThrowTypeError {
            msg: cur.read_u32()?,
        },
        97 => Instr::CallWithThis {
            dst: cur.read_u16()?,
            callee: cur.read_u16()?,
            this_reg: cur.read_u16()?,
            args_start: cur.read_u16()?,
            argc: cur.read_u16()?,
        },
        98 => Instr::GetIterator {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
            is_async: cur.read_u8()? != 0,
        },
        99 => Instr::IterStep {
            dst_val: cur.read_u16()?,
            dst_done: cur.read_u16()?,
            iter: cur.read_u16()?,
        },
        100 => Instr::IterClose {
            iter: cur.read_u16()?,
        },
        101 => Instr::Yield {
            dst: cur.read_u16()?,
            val: cur.read_u16()?,
        },
        102 => Instr::Await {
            dst: cur.read_u16()?,
            val: cur.read_u16()?,
        },
        103 => Instr::NewRegExp {
            dst: cur.read_u16()?,
            pattern: cur.read_u32()?,
            flags: cur.read_u32()?,
        },
        104 => Instr::ImportModule {
            dst: cur.read_u16()?,
            spec: cur.read_u32()?,
            is_json: cur.read_u8()? != 0,
        },
        105 => Instr::DynamicImport {
            dst: cur.read_u16()?,
            spec: cur.read_u16()?,
            opts: cur.read_u16()?,
        },
        106 => Instr::LoadImportMeta {
            dst: cur.read_u16()?,
        },
        107 => Instr::ExportBinding {
            name: cur.read_u32()?,
            val: cur.read_u16()?,
        },
        108 => Instr::ExportStar {
            ns: cur.read_u16()?,
        },
        109 => Instr::ReexportBinding {
            name: cur.read_u32()?,
            ns: cur.read_u16()?,
            src_name: cur.read_u32()?,
        },
        110 => Instr::DefineOwnProp {
            obj: cur.read_u16()?,
            key: cur.read_u32()?,
            val: cur.read_u16()?,
        },
        111 => Instr::DefineDataProp {
            obj: cur.read_u16()?,
            key: cur.read_u16()?,
            val: cur.read_u16()?,
        },
        112 => Instr::ToPropKey {
            dst: cur.read_u16()?,
            src: cur.read_u16()?,
        },
        113 => Instr::AllocPrivateBrand {
            dst: cur.read_u16()?,
        },
        114 => Instr::GetTemplateObject {
            dst: cur.read_u16()?,
            site_id: cur.read_u32()?,
        },
        115 => Instr::MakeSuppressedError {
            dst: cur.read_u16()?,
            error: cur.read_u16()?,
            suppressed: cur.read_u16()?,
        },
        _ => return Err(format!("unknown instruction opcode {op}")),
    })
}

#[inline]
fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_i16(out: &mut Vec<u8>, v: i16) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn write_rr(out: &mut Vec<u8>, op: u8, a: u16, b: u16) {
    out.push(op);
    write_u16(out, a);
    write_u16(out, b);
}

#[inline]
fn write_rrr(out: &mut Vec<u8>, op: u8, a: u16, b: u16, c: u16) {
    out.push(op);
    write_u16(out, a);
    write_u16(out, b);
    write_u16(out, c);
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.bytes.len() {
            return Err("unexpected EOF in .sjec stream".to_owned());
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
}
