//! Compact deterministic binary serialization for `.sjec` AOT bytecode modules.

use std::{marker::PhantomData, mem::MaybeUninit, ptr};

use crate::ir::{
    CompiledModule, ConstValue, ExceptionHandler, FunctionProto, Instr, ModuleDep, ReturnHandler,
    UpvalueDesc,
};

const MAGIC: &[u8; 4] = b"SJEC";
const FORMAT_VERSION: u32 = 1;
const HEADER_BYTES: usize = 8;
const SECTION_COUNT_BYTES: usize = 4 * 5;
const MAX_CONST_BYTES: usize = 9;
const MAX_INSTR_BYTES: usize = 17;
const FUNC_HEADER_BYTES: usize = 19;
const FUNC_MIN_BYTES: usize = FUNC_HEADER_BYTES + 4 * 5;
const CAPTURED_PARAM_BYTES: usize = 4;
const UPVALUE_BYTES: usize = 3;
const HANDLER_BYTES: usize = 14;
const TEMPLATE_SITE_MIN_BYTES: usize = 8;
const MODULE_DEP_BYTES: usize = 5;

/// Serializes a compiled module into the `.sjec` binary format.
pub fn encode_module(module: &CompiledModule) -> Vec<u8> {
    let max_len = max_encoded_len(module);
    let mut out = Vec::<u8>::with_capacity(max_len);
    let written = {
        let mut w = BufWriter::new(out.spare_capacity_mut());
        w.write_bytes(MAGIC);
        w.write_u32(FORMAT_VERSION);

        // String pool
        w.write_u32(module.strings.len() as u32);
        for s in &module.strings {
            let bytes = s.as_bytes();
            w.write_u32(bytes.len() as u32);
            w.write_bytes(bytes);
        }

        // Constant pool
        w.write_u32(module.constants.len() as u32);
        for &c in &module.constants {
            match c {
                ConstValue::Int(v) => w.write_op_u32(0, v as u32),
                ConstValue::Float(v) => {
                    w.write_u8_at(0, 1);
                    w.write_u64_at(1, v.to_bits());
                    w.advance(9);
                }
                ConstValue::Str(idx) => w.write_op_u32(2, idx),
                ConstValue::Bool(b) => {
                    w.write_u8_at(0, 3);
                    w.write_u8_at(1, u8::from(b));
                    w.advance(2);
                }
                ConstValue::Null => w.write_u8(4),
                ConstValue::Undefined => w.write_u8(5),
                ConstValue::BigInt(idx) => w.write_op_u32(6, idx),
            }
        }

        // Functions
        w.write_u32(module.functions.len() as u32);
        for func in &module.functions {
            encode_function(&mut w, func);
        }

        // Tagged template sites
        w.write_u32(module.template_sites.len() as u32);
        for (cooked, raw) in &module.template_sites {
            w.write_u32(cooked.len() as u32);
            for &idx in cooked {
                w.write_u32(idx);
            }
            w.write_u32(raw.len() as u32);
            for &idx in raw {
                w.write_u32(idx);
            }
        }

        // Static ES module dependencies
        w.write_u32(module.module_deps.len() as u32);
        for &dep in &module.module_deps {
            w.write_u32_at(0, dep.spec);
            w.write_u8_at(4, u8::from(dep.is_json));
            w.advance(MODULE_DEP_BYTES);
        }

        w.written()
    };

    debug_assert!(written <= max_len);
    // SAFETY: `BufWriter` initialized `written` contiguous bytes starting at `out.as_mut_ptr()`,
    // and `written <= max_len <= out.capacity()`.
    unsafe {
        out.set_len(written);
    }
    out
}

/// Computes an O(num_strings + num_funcs + num_templates) upper bound on the encoded byte length
/// without scanning `constants` or `func.code`.
fn max_encoded_len(module: &CompiledModule) -> usize {
    let add = |acc: usize, n: usize| {
        acc.checked_add(n)
            .expect("encoded .sjec module size overflow")
    };
    let mul = |a: usize, b: usize| {
        a.checked_mul(b)
            .expect("encoded .sjec module size overflow")
    };

    let mut len = HEADER_BYTES + SECTION_COUNT_BYTES;

    len = add(len, mul(module.strings.len(), 4));
    for s in &module.strings {
        len = add(len, s.len());
    }

    len = add(len, mul(module.constants.len(), MAX_CONST_BYTES));

    for f in &module.functions {
        len = add(len, FUNC_MIN_BYTES);
        len = add(len, mul(f.captured_params.len(), CAPTURED_PARAM_BYTES));
        len = add(len, mul(f.upvalues.len(), UPVALUE_BYTES));
        len = add(len, mul(f.handlers.len(), HANDLER_BYTES));
        len = add(len, mul(f.return_handlers.len(), HANDLER_BYTES));
        len = add(len, mul(f.code.len(), MAX_INSTR_BYTES));
    }

    for (cooked, raw) in &module.template_sites {
        len = add(len, TEMPLATE_SITE_MIN_BYTES);
        len = add(len, mul(cooked.len(), 4));
        len = add(len, mul(raw.len(), 4));
    }

    len = add(len, mul(module.module_deps.len(), MODULE_DEP_BYTES));
    len
}

/// Deserializes a `.sjec` binary artifact back into a `CompiledModule`.
pub fn decode_module(bytes: &[u8]) -> Result<CompiledModule, String> {
    decode_module_inner(bytes).map_err(DecodeErr::into_string)
}

fn decode_module_inner(bytes: &[u8]) -> Result<CompiledModule, DecodeErr> {
    let mut cur = Reader { rest: bytes };
    if cur.read_chunk::<4>()? != MAGIC {
        return Err(DecodeErr::InvalidMagic);
    }
    let version = cur.read_u32()?;
    if version != FORMAT_VERSION {
        return Err(DecodeErr::UnsupportedVersion(version));
    }

    let str_count = cur.read_u32()? as usize;
    if cur.rest.len() / 4 < str_count {
        return Err(DecodeErr::Eof);
    }
    let mut strings = Vec::with_capacity(str_count);
    for _ in 0..str_count {
        let len = cur.read_u32()? as usize;
        let slice = cur.read_bytes(len)?;
        let s = std::str::from_utf8(slice)
            .map_err(|_| DecodeErr::InvalidUtf8)?
            .to_owned();
        strings.push(s);
    }

    let const_count = cur.read_u32()? as usize;
    if cur.rest.len() < const_count {
        return Err(DecodeErr::Eof);
    }
    let mut constants = Vec::<ConstValue>::with_capacity(const_count);
    {
        let out = &mut constants.spare_capacity_mut()[..const_count];
        let mut i = 0;
        while i < out.len() {
            let Some(buf) = cur.rest.first_chunk::<MAX_CONST_BYTES>() else {
                break;
            };
            let (val, len) = decode_const_from_chunk(buf)?;
            debug_assert!(len <= MAX_CONST_BYTES);
            out[i].write(val);
            // SAFETY: Every arm of `decode_const_from_chunk` returns `len <= MAX_CONST_BYTES`,
            // and `first_chunk::<MAX_CONST_BYTES>()` proved `cur.rest.len() >= MAX_CONST_BYTES`.
            cur.rest = unsafe { cur.rest.get_unchecked(len..) };
            i += 1;
        }
        while i < out.len() {
            out[i].write(decode_const_tail(&mut cur)?);
            i += 1;
        }
    }
    // SAFETY: All `const_count` elements were initialized above and `ConstValue: Copy`.
    unsafe {
        constants.set_len(const_count);
    }

    let fn_count = cur.read_u32()? as usize;
    if cur.rest.len() / FUNC_MIN_BYTES < fn_count {
        return Err(DecodeErr::Eof);
    }
    let mut functions = Vec::with_capacity(fn_count);
    for _ in 0..fn_count {
        functions.push(decode_function(&mut cur)?);
    }

    let site_count = cur.read_u32()? as usize;
    if cur.rest.len() / TEMPLATE_SITE_MIN_BYTES < site_count {
        return Err(DecodeErr::Eof);
    }
    let mut template_sites = Vec::with_capacity(site_count);
    for _ in 0..site_count {
        let cooked = decode_table::<4, _>(&mut cur, |&b| u32::from_le_bytes(b))?;
        let raw = decode_table::<4, _>(&mut cur, |&b| u32::from_le_bytes(b))?;
        template_sites.push((cooked, raw));
    }

    let module_deps = decode_table::<MODULE_DEP_BYTES, _>(&mut cur, |b| ModuleDep {
        spec: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        is_json: b[4] != 0,
    })?;

    Ok(CompiledModule {
        strings,
        constants,
        functions,
        template_sites,
        module_deps,
    })
}

fn encode_function(w: &mut BufWriter<'_>, f: &FunctionProto) {
    w.write_u32_at(0, f.name_str);
    w.write_u16_at(4, f.arity);
    w.write_u8_at(6, u8::from(f.has_rest));
    w.write_u8_at(7, u8::from(f.is_arrow));
    w.write_u8_at(8, u8::from(f.is_generator));
    w.write_u8_at(9, u8::from(f.is_async));
    w.write_u8_at(10, u8::from(f.uses_arguments));
    w.write_u16_at(11, f.num_regs);
    w.write_u16_at(13, f.num_local_cells);
    w.write_u32_at(15, f.ic_count);
    w.advance(FUNC_HEADER_BYTES);

    w.write_u32(f.captured_params.len() as u32);
    for &(param, cell) in &f.captured_params {
        w.write_u16_at(0, param);
        w.write_u16_at(2, cell);
        w.advance(CAPTURED_PARAM_BYTES);
    }

    w.write_u32(f.upvalues.len() as u32);
    for &uv in &f.upvalues {
        w.write_u8_at(0, u8::from(uv.is_local));
        w.write_u16_at(1, uv.index);
        w.advance(UPVALUE_BYTES);
    }

    w.write_u32(f.handlers.len() as u32);
    for &h in &f.handlers {
        w.write_u32_at(0, h.try_start);
        w.write_u32_at(4, h.try_end);
        w.write_u32_at(8, h.catch_pc);
        w.write_u16_at(12, h.catch_reg);
        w.advance(HANDLER_BYTES);
    }

    w.write_u32(f.return_handlers.len() as u32);
    for &rh in &f.return_handlers {
        w.write_u32_at(0, rh.try_start);
        w.write_u32_at(4, rh.try_end);
        w.write_u32_at(8, rh.handler_pc);
        w.write_u16_at(12, rh.ret_reg);
        w.advance(HANDLER_BYTES);
    }

    w.write_u32(f.code.len() as u32);
    for &instr in &f.code {
        encode_instr(w, instr);
    }
}

fn decode_function(cur: &mut Reader<'_>) -> Result<FunctionProto, DecodeErr> {
    let hdr = cur.read_chunk::<FUNC_HEADER_BYTES>()?;
    let name_str = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let arity = u16::from_le_bytes([hdr[4], hdr[5]]);
    let has_rest = hdr[6] != 0;
    let is_arrow = hdr[7] != 0;
    let is_generator = hdr[8] != 0;
    let is_async = hdr[9] != 0;
    let uses_arguments = hdr[10] != 0;
    let num_regs = u16::from_le_bytes([hdr[11], hdr[12]]);
    let num_local_cells = u16::from_le_bytes([hdr[13], hdr[14]]);
    let ic_count = u32::from_le_bytes([hdr[15], hdr[16], hdr[17], hdr[18]]);

    let captured_params = decode_table::<CAPTURED_PARAM_BYTES, _>(cur, |b| {
        (
            u16::from_le_bytes([b[0], b[1]]),
            u16::from_le_bytes([b[2], b[3]]),
        )
    })?;

    let upvalues = decode_table::<UPVALUE_BYTES, _>(cur, |b| UpvalueDesc {
        is_local: b[0] != 0,
        index: u16::from_le_bytes([b[1], b[2]]),
    })?;

    let handlers = decode_table::<HANDLER_BYTES, _>(cur, |b| ExceptionHandler {
        try_start: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        try_end: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        catch_pc: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        catch_reg: u16::from_le_bytes([b[12], b[13]]),
    })?;

    let return_handlers = decode_table::<HANDLER_BYTES, _>(cur, |b| ReturnHandler {
        try_start: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        try_end: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        handler_pc: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        ret_reg: u16::from_le_bytes([b[12], b[13]]),
    })?;

    let code_len = cur.read_u32()? as usize;
    if cur.rest.len() < code_len {
        return Err(DecodeErr::Eof);
    }
    let mut code = Vec::<Instr>::with_capacity(code_len);
    {
        let out = &mut code.spare_capacity_mut()[..code_len];
        let mut i = 0;
        while i < out.len() {
            let Some(buf) = cur.rest.first_chunk::<MAX_INSTR_BYTES>() else {
                break;
            };
            let (instr, len) = decode_instr_from_chunk(buf)?;
            debug_assert!(len <= MAX_INSTR_BYTES);
            out[i].write(instr);
            // SAFETY: Every arm of `decode_instr_from_chunk` returns `len <= MAX_INSTR_BYTES`,
            // and `first_chunk::<MAX_INSTR_BYTES>()` proved `cur.rest.len() >= MAX_INSTR_BYTES`.
            cur.rest = unsafe { cur.rest.get_unchecked(len..) };
            i += 1;
        }
        while i < out.len() {
            out[i].write(decode_instr_tail(cur)?);
            i += 1;
        }
    }
    // SAFETY: All `code_len` elements were initialized above and `Instr: Copy`.
    unsafe {
        code.set_len(code_len);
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
fn encode_instr(w: &mut BufWriter<'_>, instr: Instr) {
    match instr {
        Instr::LoadConst { dst, idx } => w.write_op_u16_u32(0, dst, idx),
        Instr::LoadInt { dst, imm } => w.write_op_u16_u32(1, dst, imm as u32),
        Instr::LoadUndef { dst } => w.write_op_u16(2, dst),
        Instr::LoadNull { dst } => w.write_op_u16(3, dst),
        Instr::LoadTrue { dst } => w.write_op_u16(4, dst),
        Instr::LoadFalse { dst } => w.write_op_u16(5, dst),
        Instr::LoadThis { dst } => w.write_op_u16(6, dst),
        Instr::Move { dst, src } => w.write_op_u16x2(7, dst, src),
        Instr::GetGlobal { dst, name } => w.write_op_u16_u32(8, dst, name),
        Instr::SetGlobal { name, src } => w.write_op_u32_u16(9, name, src),
        Instr::GetUpval { dst, idx } => w.write_op_u16x2(10, dst, idx),
        Instr::SetUpval { idx, src } => w.write_op_u16x2(11, idx, src),
        Instr::GetLocalCell { dst, slot } => w.write_op_u16x2(12, dst, slot),
        Instr::SetLocalCell { slot, src } => w.write_op_u16x2(13, slot, src),
        Instr::Add { dst, lhs, rhs } => w.write_op_u16x3(14, dst, lhs, rhs),
        Instr::AddIntImm { dst, lhs, imm } => w.write_op_u16x3(15, dst, lhs, imm as u16),
        Instr::Sub { dst, lhs, rhs } => w.write_op_u16x3(16, dst, lhs, rhs),
        Instr::SubIntImm { dst, lhs, imm } => w.write_op_u16x3(17, dst, lhs, imm as u16),
        Instr::Mul { dst, lhs, rhs } => w.write_op_u16x3(18, dst, lhs, rhs),
        Instr::Div { dst, lhs, rhs } => w.write_op_u16x3(19, dst, lhs, rhs),
        Instr::Rem { dst, lhs, rhs } => w.write_op_u16x3(20, dst, lhs, rhs),
        Instr::Pow { dst, lhs, rhs } => w.write_op_u16x3(21, dst, lhs, rhs),
        Instr::Neg { dst, src } => w.write_op_u16x2(22, dst, src),
        Instr::BitNot { dst, src } => w.write_op_u16x2(23, dst, src),
        Instr::BitAnd { dst, lhs, rhs } => w.write_op_u16x3(24, dst, lhs, rhs),
        Instr::BitOr { dst, lhs, rhs } => w.write_op_u16x3(25, dst, lhs, rhs),
        Instr::BitXor { dst, lhs, rhs } => w.write_op_u16x3(26, dst, lhs, rhs),
        Instr::Shl { dst, lhs, rhs } => w.write_op_u16x3(27, dst, lhs, rhs),
        Instr::Shr { dst, lhs, rhs } => w.write_op_u16x3(28, dst, lhs, rhs),
        Instr::Ushr { dst, lhs, rhs } => w.write_op_u16x3(29, dst, lhs, rhs),
        Instr::Inc { reg } => w.write_op_u16(30, reg),
        Instr::Dec { reg } => w.write_op_u16(31, reg),
        Instr::ToNumber { dst, src } => w.write_op_u16x2(32, dst, src),
        Instr::Not { dst, src } => w.write_op_u16x2(33, dst, src),
        Instr::TypeOf { dst, src } => w.write_op_u16x2(34, dst, src),
        Instr::StrictEq { dst, lhs, rhs } => w.write_op_u16x3(35, dst, lhs, rhs),
        Instr::StrictNe { dst, lhs, rhs } => w.write_op_u16x3(36, dst, lhs, rhs),
        Instr::Eq { dst, lhs, rhs } => w.write_op_u16x3(37, dst, lhs, rhs),
        Instr::Ne { dst, lhs, rhs } => w.write_op_u16x3(38, dst, lhs, rhs),
        Instr::Lt { dst, lhs, rhs } => w.write_op_u16x3(39, dst, lhs, rhs),
        Instr::Le { dst, lhs, rhs } => w.write_op_u16x3(40, dst, lhs, rhs),
        Instr::Gt { dst, lhs, rhs } => w.write_op_u16x3(41, dst, lhs, rhs),
        Instr::Ge { dst, lhs, rhs } => w.write_op_u16x3(42, dst, lhs, rhs),
        Instr::In { dst, lhs, rhs } => w.write_op_u16x3(43, dst, lhs, rhs),
        Instr::InstanceOf { dst, lhs, rhs } => w.write_op_u16x3(44, dst, lhs, rhs),
        Instr::Jump { target } => w.write_op_u32(45, target),
        Instr::JumpIfFalse { cond, target } => w.write_op_u16_u32(46, cond, target),
        Instr::JumpIfTrue { cond, target } => w.write_op_u16_u32(47, cond, target),
        Instr::JumpIfNullish { val, target } => w.write_op_u16_u32(48, val, target),
        Instr::JumpIfNotNullish { val, target } => w.write_op_u16_u32(49, val, target),
        Instr::LtJumpFalse { lhs, rhs, target } => w.write_op_u16x2_u32(50, lhs, rhs, target),
        Instr::LeJumpFalse { lhs, rhs, target } => w.write_op_u16x2_u32(51, lhs, rhs, target),
        Instr::LtIntImmJumpFalse { lhs, imm, target } => {
            w.write_op_u16x2_u32(52, lhs, imm as u16, target);
        }
        Instr::NewObject { dst, cap } => w.write_op_u16x2(53, dst, cap),
        Instr::NewArray { dst, start, count } => w.write_op_u16x3(54, dst, start, count),
        Instr::ArrayPush { arr, val } => w.write_op_u16x2(55, arr, val),
        Instr::ArraySpread { arr, src } => w.write_op_u16x2(56, arr, src),
        Instr::ObjectSpread { obj, src } => w.write_op_u16x2(57, obj, src),
        Instr::GetProp { dst, obj, key, ic } => {
            w.write_u8_at(0, 58);
            w.write_u16_at(1, dst);
            w.write_u16_at(3, obj);
            w.write_u32_at(5, key);
            w.write_u32_at(9, ic);
            w.advance(13);
        }
        Instr::SetProp { obj, key, val, ic } => {
            w.write_u8_at(0, 59);
            w.write_u16_at(1, obj);
            w.write_u32_at(3, key);
            w.write_u16_at(7, val);
            w.write_u32_at(9, ic);
            w.advance(13);
        }
        Instr::GetElem { dst, obj, key } => w.write_op_u16x3(60, dst, obj, key),
        Instr::SetElem { obj, key, val } => w.write_op_u16x3(61, obj, key, val),
        Instr::DeleteElem { dst, obj, key } => w.write_op_u16x3(62, dst, obj, key),
        Instr::ObjectKeys { dst, obj } => w.write_op_u16x2(63, dst, obj),
        Instr::SetProto { obj, proto } => w.write_op_u16x2(64, obj, proto),
        Instr::MakeClosure { dst, proto_id } => w.write_op_u16_u32(65, dst, proto_id),
        Instr::Call {
            dst,
            callee,
            args_start,
            argc,
        } => w.write_op_u16x4(66, dst, callee, args_start, argc),
        Instr::CallMethod {
            dst,
            obj,
            key,
            args_start,
            argc,
            ic,
        } => {
            w.write_u8_at(0, 67);
            w.write_u16_at(1, dst);
            w.write_u16_at(3, obj);
            w.write_u32_at(5, key);
            w.write_u16_at(9, args_start);
            w.write_u16_at(11, argc);
            w.write_u32_at(13, ic);
            w.advance(17);
        }
        Instr::CallKnown {
            dst,
            proto_id,
            args_start,
            argc,
        } => w.write_op_u16_u32_u16x2(68, dst, proto_id, args_start, argc),
        Instr::CallSpread {
            dst,
            callee,
            this_reg,
            args_arr,
        } => w.write_op_u16x4(69, dst, callee, this_reg, args_arr),
        Instr::Construct {
            dst,
            callee,
            args_start,
            argc,
        } => w.write_op_u16x4(70, dst, callee, args_start, argc),
        Instr::Return { val } => w.write_op_u16(71, val),
        Instr::Throw { val } => w.write_op_u16(72, val),
        Instr::Nop => w.write_u8(73),
        Instr::DefineAccessor {
            obj,
            key,
            func,
            is_setter,
        } => {
            w.write_u8_at(0, 74);
            w.write_u16_at(1, obj);
            w.write_u16_at(3, key);
            w.write_u16_at(5, func);
            w.write_u8_at(7, u8::from(is_setter));
            w.advance(8);
        }
        Instr::ToString { dst, src } => w.write_op_u16x2(75, dst, src),
        Instr::GetGlobalOrUndef { dst, name } => w.write_op_u16_u32(76, dst, name),
        Instr::ReboxLocalCell { slot } => w.write_op_u16(77, slot),
        Instr::LoadNewTarget { dst } => w.write_op_u16(78, dst),
        Instr::LoadArguments { dst } => w.write_op_u16(79, dst),
        Instr::FreezeObject { obj } => w.write_op_u16(80, obj),
        Instr::SetHomeObject { func, home } => w.write_op_u16x2(81, func, home),
        Instr::SetSuperCtor { func, super_ctor } => w.write_op_u16x2(82, func, super_ctor),
        Instr::SetFieldInit { func, init_fn } => w.write_op_u16x2(83, func, init_fn),
        Instr::SuperCall {
            dst,
            args_start,
            argc,
        } => w.write_op_u16x3(84, dst, args_start, argc),
        Instr::GetSuperProp { dst, key } => w.write_op_u16_u32(85, dst, key),
        Instr::GetSuperElem { dst, key } => w.write_op_u16x2(86, dst, key),
        Instr::DefinePrivate {
            obj,
            brand,
            slot_id,
            val,
            kind,
        } => {
            w.write_u8_at(0, 87);
            w.write_u16_at(1, obj);
            w.write_u16_at(3, brand);
            w.write_u32_at(5, slot_id);
            w.write_u16_at(9, val);
            w.write_u8_at(11, kind);
            w.advance(12);
        }
        Instr::GetPrivate {
            dst,
            obj,
            brand,
            slot_id,
        } => w.write_op_u16x3_u32(88, dst, obj, brand, slot_id),
        Instr::SetPrivate {
            obj,
            brand,
            slot_id,
            val,
        } => {
            w.write_u8_at(0, 89);
            w.write_u16_at(1, obj);
            w.write_u16_at(3, brand);
            w.write_u32_at(5, slot_id);
            w.write_u16_at(9, val);
            w.advance(11);
        }
        Instr::HasPrivate {
            dst,
            obj,
            brand,
            slot_id,
        } => w.write_op_u16x3_u32(90, dst, obj, brand, slot_id),
        Instr::PushWith { obj } => w.write_op_u16(91, obj),
        Instr::PopWith => w.write_u8(92),
        Instr::GetWithVar {
            dst,
            name,
            limit,
            has_lexical,
        } => {
            w.write_u8_at(0, 93);
            w.write_u16_at(1, dst);
            w.write_u32_at(3, name);
            w.write_u16_at(7, limit);
            w.write_u8_at(9, u8::from(has_lexical));
            w.advance(10);
        }
        Instr::SetWithVar {
            handled,
            name,
            src,
            limit,
        } => w.write_op_u16_u32_u16x2(94, handled, name, src, limit),
        Instr::Dispose { reg, is_async } => {
            w.write_u8_at(0, 95);
            w.write_u16_at(1, reg);
            w.write_u8_at(3, u8::from(is_async));
            w.advance(4);
        }
        Instr::ThrowTypeError { msg } => w.write_op_u32(96, msg),
        Instr::CallWithThis {
            dst,
            callee,
            this_reg,
            args_start,
            argc,
        } => {
            w.write_u8_at(0, 97);
            w.write_u16_at(1, dst);
            w.write_u16_at(3, callee);
            w.write_u16_at(5, this_reg);
            w.write_u16_at(7, args_start);
            w.write_u16_at(9, argc);
            w.advance(11);
        }
        Instr::GetIterator { dst, src, is_async } => {
            w.write_u8_at(0, 98);
            w.write_u16_at(1, dst);
            w.write_u16_at(3, src);
            w.write_u8_at(5, u8::from(is_async));
            w.advance(6);
        }
        Instr::IterStep {
            dst_val,
            dst_done,
            iter,
        } => w.write_op_u16x3(99, dst_val, dst_done, iter),
        Instr::IterClose { iter } => w.write_op_u16(100, iter),
        Instr::Yield { dst, val } => w.write_op_u16x2(101, dst, val),
        Instr::Await { dst, val } => w.write_op_u16x2(102, dst, val),
        Instr::NewRegExp {
            dst,
            pattern,
            flags,
        } => {
            w.write_u8_at(0, 103);
            w.write_u16_at(1, dst);
            w.write_u32_at(3, pattern);
            w.write_u32_at(7, flags);
            w.advance(11);
        }
        Instr::ImportModule { dst, spec, is_json } => {
            w.write_u8_at(0, 104);
            w.write_u16_at(1, dst);
            w.write_u32_at(3, spec);
            w.write_u8_at(7, u8::from(is_json));
            w.advance(8);
        }
        Instr::DynamicImport { dst, spec, opts } => w.write_op_u16x3(105, dst, spec, opts),
        Instr::LoadImportMeta { dst } => w.write_op_u16(106, dst),
        Instr::ExportBinding { name, val } => w.write_op_u32_u16(107, name, val),
        Instr::ExportStar { ns } => w.write_op_u16(108, ns),
        Instr::ReexportBinding { name, ns, src_name } => {
            w.write_u8_at(0, 109);
            w.write_u32_at(1, name);
            w.write_u16_at(5, ns);
            w.write_u32_at(7, src_name);
            w.advance(11);
        }
        Instr::DefineOwnProp { obj, key, val } => {
            w.write_u8_at(0, 110);
            w.write_u16_at(1, obj);
            w.write_u32_at(3, key);
            w.write_u16_at(7, val);
            w.advance(9);
        }
        Instr::DefineDataProp { obj, key, val } => w.write_op_u16x3(111, obj, key, val),
        Instr::ToPropKey { dst, src } => w.write_op_u16x2(112, dst, src),
        Instr::AllocPrivateBrand { dst } => w.write_op_u16(113, dst),
        Instr::GetTemplateObject { dst, site_id } => w.write_op_u16_u32(114, dst, site_id),
        Instr::MakeSuppressedError {
            dst,
            error,
            suppressed,
        } => w.write_op_u16x3(115, dst, error, suppressed),
    }
}

#[inline(always)]
fn decode_const_from_chunk(buf: &[u8; MAX_CONST_BYTES]) -> Result<(ConstValue, usize), DecodeErr> {
    Ok(match buf[0] {
        0 => (
            ConstValue::Int(i32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]])),
            5,
        ),
        1 => (
            ConstValue::Float(f64::from_le_bytes([
                buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], buf[8],
            ])),
            9,
        ),
        2 => (
            ConstValue::Str(u32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]])),
            5,
        ),
        3 => (ConstValue::Bool(buf[1] != 0), 2),
        4 => (ConstValue::Null, 1),
        5 => (ConstValue::Undefined, 1),
        6 => (
            ConstValue::BigInt(u32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]])),
            5,
        ),
        tag => return Err(DecodeErr::UnknownConstTag(tag)),
    })
}

#[cold]
#[inline(never)]
fn decode_const_tail(cur: &mut Reader<'_>) -> Result<ConstValue, DecodeErr> {
    let rem = cur.rest.len();
    if rem == 0 {
        return Err(DecodeErr::Eof);
    }
    let mut tmp = [0u8; MAX_CONST_BYTES];
    tmp[..rem].copy_from_slice(cur.rest);
    let (val, len) = decode_const_from_chunk(&tmp)?;
    let Some(tail) = cur.rest.get(len..) else {
        return Err(DecodeErr::Eof);
    };
    cur.rest = tail;
    Ok(val)
}

#[inline(always)]
fn read_u16_at(buf: &[u8; MAX_INSTR_BYTES], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn read_i16_at(buf: &[u8; MAX_INSTR_BYTES], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn read_u32_at(buf: &[u8; MAX_INSTR_BYTES], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
fn read_i32_at(buf: &[u8; MAX_INSTR_BYTES], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
fn decode_instr_from_chunk(buf: &[u8; MAX_INSTR_BYTES]) -> Result<(Instr, usize), DecodeErr> {
    Ok(match buf[0] {
        0 => (
            Instr::LoadConst {
                dst: read_u16_at(buf, 1),
                idx: read_u32_at(buf, 3),
            },
            7,
        ),
        1 => (
            Instr::LoadInt {
                dst: read_u16_at(buf, 1),
                imm: read_i32_at(buf, 3),
            },
            7,
        ),
        2 => (
            Instr::LoadUndef {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        3 => (
            Instr::LoadNull {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        4 => (
            Instr::LoadTrue {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        5 => (
            Instr::LoadFalse {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        6 => (
            Instr::LoadThis {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        7 => (
            Instr::Move {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        8 => (
            Instr::GetGlobal {
                dst: read_u16_at(buf, 1),
                name: read_u32_at(buf, 3),
            },
            7,
        ),
        9 => (
            Instr::SetGlobal {
                name: read_u32_at(buf, 1),
                src: read_u16_at(buf, 5),
            },
            7,
        ),
        10 => (
            Instr::GetUpval {
                dst: read_u16_at(buf, 1),
                idx: read_u16_at(buf, 3),
            },
            5,
        ),
        11 => (
            Instr::SetUpval {
                idx: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        12 => (
            Instr::GetLocalCell {
                dst: read_u16_at(buf, 1),
                slot: read_u16_at(buf, 3),
            },
            5,
        ),
        13 => (
            Instr::SetLocalCell {
                slot: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        14 => (
            Instr::Add {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        15 => (
            Instr::AddIntImm {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                imm: read_i16_at(buf, 5),
            },
            7,
        ),
        16 => (
            Instr::Sub {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        17 => (
            Instr::SubIntImm {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                imm: read_i16_at(buf, 5),
            },
            7,
        ),
        18 => (
            Instr::Mul {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        19 => (
            Instr::Div {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        20 => (
            Instr::Rem {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        21 => (
            Instr::Pow {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        22 => (
            Instr::Neg {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        23 => (
            Instr::BitNot {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        24 => (
            Instr::BitAnd {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        25 => (
            Instr::BitOr {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        26 => (
            Instr::BitXor {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        27 => (
            Instr::Shl {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        28 => (
            Instr::Shr {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        29 => (
            Instr::Ushr {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        30 => (
            Instr::Inc {
                reg: read_u16_at(buf, 1),
            },
            3,
        ),
        31 => (
            Instr::Dec {
                reg: read_u16_at(buf, 1),
            },
            3,
        ),
        32 => (
            Instr::ToNumber {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        33 => (
            Instr::Not {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        34 => (
            Instr::TypeOf {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        35 => (
            Instr::StrictEq {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        36 => (
            Instr::StrictNe {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        37 => (
            Instr::Eq {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        38 => (
            Instr::Ne {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        39 => (
            Instr::Lt {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        40 => (
            Instr::Le {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        41 => (
            Instr::Gt {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        42 => (
            Instr::Ge {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        43 => (
            Instr::In {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        44 => (
            Instr::InstanceOf {
                dst: read_u16_at(buf, 1),
                lhs: read_u16_at(buf, 3),
                rhs: read_u16_at(buf, 5),
            },
            7,
        ),
        45 => (
            Instr::Jump {
                target: read_u32_at(buf, 1),
            },
            5,
        ),
        46 => (
            Instr::JumpIfFalse {
                cond: read_u16_at(buf, 1),
                target: read_u32_at(buf, 3),
            },
            7,
        ),
        47 => (
            Instr::JumpIfTrue {
                cond: read_u16_at(buf, 1),
                target: read_u32_at(buf, 3),
            },
            7,
        ),
        48 => (
            Instr::JumpIfNullish {
                val: read_u16_at(buf, 1),
                target: read_u32_at(buf, 3),
            },
            7,
        ),
        49 => (
            Instr::JumpIfNotNullish {
                val: read_u16_at(buf, 1),
                target: read_u32_at(buf, 3),
            },
            7,
        ),
        50 => (
            Instr::LtJumpFalse {
                lhs: read_u16_at(buf, 1),
                rhs: read_u16_at(buf, 3),
                target: read_u32_at(buf, 5),
            },
            9,
        ),
        51 => (
            Instr::LeJumpFalse {
                lhs: read_u16_at(buf, 1),
                rhs: read_u16_at(buf, 3),
                target: read_u32_at(buf, 5),
            },
            9,
        ),
        52 => (
            Instr::LtIntImmJumpFalse {
                lhs: read_u16_at(buf, 1),
                imm: read_i16_at(buf, 3),
                target: read_u32_at(buf, 5),
            },
            9,
        ),
        53 => (
            Instr::NewObject {
                dst: read_u16_at(buf, 1),
                cap: read_u16_at(buf, 3),
            },
            5,
        ),
        54 => (
            Instr::NewArray {
                dst: read_u16_at(buf, 1),
                start: read_u16_at(buf, 3),
                count: read_u16_at(buf, 5),
            },
            7,
        ),
        55 => (
            Instr::ArrayPush {
                arr: read_u16_at(buf, 1),
                val: read_u16_at(buf, 3),
            },
            5,
        ),
        56 => (
            Instr::ArraySpread {
                arr: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        57 => (
            Instr::ObjectSpread {
                obj: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        58 => (
            Instr::GetProp {
                dst: read_u16_at(buf, 1),
                obj: read_u16_at(buf, 3),
                key: read_u32_at(buf, 5),
                ic: read_u32_at(buf, 9),
            },
            13,
        ),
        59 => (
            Instr::SetProp {
                obj: read_u16_at(buf, 1),
                key: read_u32_at(buf, 3),
                val: read_u16_at(buf, 7),
                ic: read_u32_at(buf, 9),
            },
            13,
        ),
        60 => (
            Instr::GetElem {
                dst: read_u16_at(buf, 1),
                obj: read_u16_at(buf, 3),
                key: read_u16_at(buf, 5),
            },
            7,
        ),
        61 => (
            Instr::SetElem {
                obj: read_u16_at(buf, 1),
                key: read_u16_at(buf, 3),
                val: read_u16_at(buf, 5),
            },
            7,
        ),
        62 => (
            Instr::DeleteElem {
                dst: read_u16_at(buf, 1),
                obj: read_u16_at(buf, 3),
                key: read_u16_at(buf, 5),
            },
            7,
        ),
        63 => (
            Instr::ObjectKeys {
                dst: read_u16_at(buf, 1),
                obj: read_u16_at(buf, 3),
            },
            5,
        ),
        64 => (
            Instr::SetProto {
                obj: read_u16_at(buf, 1),
                proto: read_u16_at(buf, 3),
            },
            5,
        ),
        65 => (
            Instr::MakeClosure {
                dst: read_u16_at(buf, 1),
                proto_id: read_u32_at(buf, 3),
            },
            7,
        ),
        66 => (
            Instr::Call {
                dst: read_u16_at(buf, 1),
                callee: read_u16_at(buf, 3),
                args_start: read_u16_at(buf, 5),
                argc: read_u16_at(buf, 7),
            },
            9,
        ),
        67 => (
            Instr::CallMethod {
                dst: read_u16_at(buf, 1),
                obj: read_u16_at(buf, 3),
                key: read_u32_at(buf, 5),
                args_start: read_u16_at(buf, 9),
                argc: read_u16_at(buf, 11),
                ic: read_u32_at(buf, 13),
            },
            17,
        ),
        68 => (
            Instr::CallKnown {
                dst: read_u16_at(buf, 1),
                proto_id: read_u32_at(buf, 3),
                args_start: read_u16_at(buf, 7),
                argc: read_u16_at(buf, 9),
            },
            11,
        ),
        69 => (
            Instr::CallSpread {
                dst: read_u16_at(buf, 1),
                callee: read_u16_at(buf, 3),
                this_reg: read_u16_at(buf, 5),
                args_arr: read_u16_at(buf, 7),
            },
            9,
        ),
        70 => (
            Instr::Construct {
                dst: read_u16_at(buf, 1),
                callee: read_u16_at(buf, 3),
                args_start: read_u16_at(buf, 5),
                argc: read_u16_at(buf, 7),
            },
            9,
        ),
        71 => (
            Instr::Return {
                val: read_u16_at(buf, 1),
            },
            3,
        ),
        72 => (
            Instr::Throw {
                val: read_u16_at(buf, 1),
            },
            3,
        ),
        73 => (Instr::Nop, 1),
        74 => (
            Instr::DefineAccessor {
                obj: read_u16_at(buf, 1),
                key: read_u16_at(buf, 3),
                func: read_u16_at(buf, 5),
                is_setter: buf[7] != 0,
            },
            8,
        ),
        75 => (
            Instr::ToString {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        76 => (
            Instr::GetGlobalOrUndef {
                dst: read_u16_at(buf, 1),
                name: read_u32_at(buf, 3),
            },
            7,
        ),
        77 => (
            Instr::ReboxLocalCell {
                slot: read_u16_at(buf, 1),
            },
            3,
        ),
        78 => (
            Instr::LoadNewTarget {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        79 => (
            Instr::LoadArguments {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        80 => (
            Instr::FreezeObject {
                obj: read_u16_at(buf, 1),
            },
            3,
        ),
        81 => (
            Instr::SetHomeObject {
                func: read_u16_at(buf, 1),
                home: read_u16_at(buf, 3),
            },
            5,
        ),
        82 => (
            Instr::SetSuperCtor {
                func: read_u16_at(buf, 1),
                super_ctor: read_u16_at(buf, 3),
            },
            5,
        ),
        83 => (
            Instr::SetFieldInit {
                func: read_u16_at(buf, 1),
                init_fn: read_u16_at(buf, 3),
            },
            5,
        ),
        84 => (
            Instr::SuperCall {
                dst: read_u16_at(buf, 1),
                args_start: read_u16_at(buf, 3),
                argc: read_u16_at(buf, 5),
            },
            7,
        ),
        85 => (
            Instr::GetSuperProp {
                dst: read_u16_at(buf, 1),
                key: read_u32_at(buf, 3),
            },
            7,
        ),
        86 => (
            Instr::GetSuperElem {
                dst: read_u16_at(buf, 1),
                key: read_u16_at(buf, 3),
            },
            5,
        ),
        87 => (
            Instr::DefinePrivate {
                obj: read_u16_at(buf, 1),
                brand: read_u16_at(buf, 3),
                slot_id: read_u32_at(buf, 5),
                val: read_u16_at(buf, 9),
                kind: buf[11],
            },
            12,
        ),
        88 => (
            Instr::GetPrivate {
                dst: read_u16_at(buf, 1),
                obj: read_u16_at(buf, 3),
                brand: read_u16_at(buf, 5),
                slot_id: read_u32_at(buf, 7),
            },
            11,
        ),
        89 => (
            Instr::SetPrivate {
                obj: read_u16_at(buf, 1),
                brand: read_u16_at(buf, 3),
                slot_id: read_u32_at(buf, 5),
                val: read_u16_at(buf, 9),
            },
            11,
        ),
        90 => (
            Instr::HasPrivate {
                dst: read_u16_at(buf, 1),
                obj: read_u16_at(buf, 3),
                brand: read_u16_at(buf, 5),
                slot_id: read_u32_at(buf, 7),
            },
            11,
        ),
        91 => (
            Instr::PushWith {
                obj: read_u16_at(buf, 1),
            },
            3,
        ),
        92 => (Instr::PopWith, 1),
        93 => (
            Instr::GetWithVar {
                dst: read_u16_at(buf, 1),
                name: read_u32_at(buf, 3),
                limit: read_u16_at(buf, 7),
                has_lexical: buf[9] != 0,
            },
            10,
        ),
        94 => (
            Instr::SetWithVar {
                handled: read_u16_at(buf, 1),
                name: read_u32_at(buf, 3),
                src: read_u16_at(buf, 7),
                limit: read_u16_at(buf, 9),
            },
            11,
        ),
        95 => (
            Instr::Dispose {
                reg: read_u16_at(buf, 1),
                is_async: buf[3] != 0,
            },
            4,
        ),
        96 => (
            Instr::ThrowTypeError {
                msg: read_u32_at(buf, 1),
            },
            5,
        ),
        97 => (
            Instr::CallWithThis {
                dst: read_u16_at(buf, 1),
                callee: read_u16_at(buf, 3),
                this_reg: read_u16_at(buf, 5),
                args_start: read_u16_at(buf, 7),
                argc: read_u16_at(buf, 9),
            },
            11,
        ),
        98 => (
            Instr::GetIterator {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
                is_async: buf[5] != 0,
            },
            6,
        ),
        99 => (
            Instr::IterStep {
                dst_val: read_u16_at(buf, 1),
                dst_done: read_u16_at(buf, 3),
                iter: read_u16_at(buf, 5),
            },
            7,
        ),
        100 => (
            Instr::IterClose {
                iter: read_u16_at(buf, 1),
            },
            3,
        ),
        101 => (
            Instr::Yield {
                dst: read_u16_at(buf, 1),
                val: read_u16_at(buf, 3),
            },
            5,
        ),
        102 => (
            Instr::Await {
                dst: read_u16_at(buf, 1),
                val: read_u16_at(buf, 3),
            },
            5,
        ),
        103 => (
            Instr::NewRegExp {
                dst: read_u16_at(buf, 1),
                pattern: read_u32_at(buf, 3),
                flags: read_u32_at(buf, 7),
            },
            11,
        ),
        104 => (
            Instr::ImportModule {
                dst: read_u16_at(buf, 1),
                spec: read_u32_at(buf, 3),
                is_json: buf[7] != 0,
            },
            8,
        ),
        105 => (
            Instr::DynamicImport {
                dst: read_u16_at(buf, 1),
                spec: read_u16_at(buf, 3),
                opts: read_u16_at(buf, 5),
            },
            7,
        ),
        106 => (
            Instr::LoadImportMeta {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        107 => (
            Instr::ExportBinding {
                name: read_u32_at(buf, 1),
                val: read_u16_at(buf, 5),
            },
            7,
        ),
        108 => (
            Instr::ExportStar {
                ns: read_u16_at(buf, 1),
            },
            3,
        ),
        109 => (
            Instr::ReexportBinding {
                name: read_u32_at(buf, 1),
                ns: read_u16_at(buf, 5),
                src_name: read_u32_at(buf, 7),
            },
            11,
        ),
        110 => (
            Instr::DefineOwnProp {
                obj: read_u16_at(buf, 1),
                key: read_u32_at(buf, 3),
                val: read_u16_at(buf, 7),
            },
            9,
        ),
        111 => (
            Instr::DefineDataProp {
                obj: read_u16_at(buf, 1),
                key: read_u16_at(buf, 3),
                val: read_u16_at(buf, 5),
            },
            7,
        ),
        112 => (
            Instr::ToPropKey {
                dst: read_u16_at(buf, 1),
                src: read_u16_at(buf, 3),
            },
            5,
        ),
        113 => (
            Instr::AllocPrivateBrand {
                dst: read_u16_at(buf, 1),
            },
            3,
        ),
        114 => (
            Instr::GetTemplateObject {
                dst: read_u16_at(buf, 1),
                site_id: read_u32_at(buf, 3),
            },
            7,
        ),
        115 => (
            Instr::MakeSuppressedError {
                dst: read_u16_at(buf, 1),
                error: read_u16_at(buf, 3),
                suppressed: read_u16_at(buf, 5),
            },
            7,
        ),
        op => return Err(DecodeErr::UnknownOpcode(op)),
    })
}

#[cold]
#[inline(never)]
fn decode_instr_tail(cur: &mut Reader<'_>) -> Result<Instr, DecodeErr> {
    let rem = cur.rest.len();
    if rem == 0 {
        return Err(DecodeErr::Eof);
    }
    let mut tmp = [0u8; MAX_INSTR_BYTES];
    tmp[..rem].copy_from_slice(cur.rest);
    let (instr, len) = decode_instr_from_chunk(&tmp)?;
    let Some(tail) = cur.rest.get(len..) else {
        return Err(DecodeErr::Eof);
    };
    cur.rest = tail;
    Ok(instr)
}

#[inline(always)]
fn decode_table<const STRIDE: usize, T>(
    cur: &mut Reader<'_>,
    decode: impl Fn(&[u8; STRIDE]) -> T,
) -> Result<Vec<T>, DecodeErr> {
    let count = cur.read_u32()? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let chunks = cur.read_table::<STRIDE>(count)?;
    Ok(chunks.iter().map(decode).collect())
}

struct BufWriter<'a> {
    ptr: *mut u8,
    start: *mut u8,
    #[cfg(debug_assertions)]
    end: *mut u8,
    _marker: PhantomData<&'a mut [MaybeUninit<u8>]>,
}

impl<'a> BufWriter<'a> {
    #[inline]
    fn new(buf: &'a mut [MaybeUninit<u8>]) -> Self {
        #[cfg(debug_assertions)]
        let len = buf.len();
        let ptr = buf.as_mut_ptr().cast::<u8>();
        Self {
            ptr,
            start: ptr,
            #[cfg(debug_assertions)]
            // SAFETY: `ptr.add(len)` is the valid one-past-the-end pointer for `buf`.
            end: unsafe { ptr.add(len) },
            _marker: PhantomData,
        }
    }

    #[inline]
    fn written(&self) -> usize {
        // SAFETY: `self.ptr` was advanced from `self.start` within the same buffer.
        unsafe { self.ptr.offset_from(self.start) as usize }
    }

    #[inline(always)]
    fn write_u8_at(&mut self, off: usize, v: u8) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } > off as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module)` bytes which upper-bounds all writes.
        unsafe {
            self.ptr.add(off).write(v);
        }
    }

    #[inline(always)]
    fn write_u16_at(&mut self, off: usize, v: u16) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= (off + 2) as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module)` bytes which upper-bounds all writes.
        unsafe {
            self.ptr.add(off).cast::<u16>().write_unaligned(v.to_le());
        }
    }

    #[inline(always)]
    fn write_u32_at(&mut self, off: usize, v: u32) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= (off + 4) as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module)` bytes which upper-bounds all writes.
        unsafe {
            self.ptr.add(off).cast::<u32>().write_unaligned(v.to_le());
        }
    }

    #[inline(always)]
    fn write_u64_at(&mut self, off: usize, v: u64) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= (off + 8) as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module)` bytes which upper-bounds all writes.
        unsafe {
            self.ptr.add(off).cast::<u64>().write_unaligned(v.to_le());
        }
    }

    #[inline(always)]
    fn advance(&mut self, n: usize) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= n as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module)` bytes which upper-bounds all writes.
        unsafe {
            self.ptr = self.ptr.add(n);
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, v: u8) {
        self.write_u8_at(0, v);
        self.advance(1);
    }

    #[inline(always)]
    fn write_bytes(&mut self, bytes: &[u8]) {
        let n = bytes.len();
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= n as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module)` bytes which upper-bounds all writes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, n);
            self.ptr = self.ptr.add(n);
        }
    }

    #[inline(always)]
    fn write_u32(&mut self, v: u32) {
        self.write_u32_at(0, v);
        self.advance(4);
    }

    #[inline(always)]
    fn write_op_u16(&mut self, op: u8, a: u16) {
        self.write_u8_at(0, op);
        self.write_u16_at(1, a);
        self.advance(3);
    }

    #[inline(always)]
    fn write_op_u32(&mut self, op: u8, a: u32) {
        self.write_u8_at(0, op);
        self.write_u32_at(1, a);
        self.advance(5);
    }

    #[inline(always)]
    fn write_op_u16x2(&mut self, op: u8, a: u16, b: u16) {
        self.write_u8_at(0, op);
        self.write_u16_at(1, a);
        self.write_u16_at(3, b);
        self.advance(5);
    }

    #[inline(always)]
    fn write_op_u16x3(&mut self, op: u8, a: u16, b: u16, c: u16) {
        self.write_u8_at(0, op);
        self.write_u16_at(1, a);
        self.write_u16_at(3, b);
        self.write_u16_at(5, c);
        self.advance(7);
    }

    #[inline(always)]
    fn write_op_u16_u32(&mut self, op: u8, a: u16, b: u32) {
        self.write_u8_at(0, op);
        self.write_u16_at(1, a);
        self.write_u32_at(3, b);
        self.advance(7);
    }

    #[inline(always)]
    fn write_op_u32_u16(&mut self, op: u8, a: u32, b: u16) {
        self.write_u8_at(0, op);
        self.write_u32_at(1, a);
        self.write_u16_at(5, b);
        self.advance(7);
    }

    #[inline(always)]
    fn write_op_u16x2_u32(&mut self, op: u8, a: u16, b: u16, c: u32) {
        self.write_u8_at(0, op);
        self.write_u16_at(1, a);
        self.write_u16_at(3, b);
        self.write_u32_at(5, c);
        self.advance(9);
    }

    #[inline(always)]
    fn write_op_u16x4(&mut self, op: u8, a: u16, b: u16, c: u16, d: u16) {
        self.write_u8_at(0, op);
        self.write_u16_at(1, a);
        self.write_u16_at(3, b);
        self.write_u16_at(5, c);
        self.write_u16_at(7, d);
        self.advance(9);
    }

    #[inline(always)]
    fn write_op_u16_u32_u16x2(&mut self, op: u8, a: u16, b: u32, c: u16, d: u16) {
        self.write_u8_at(0, op);
        self.write_u16_at(1, a);
        self.write_u32_at(3, b);
        self.write_u16_at(7, c);
        self.write_u16_at(9, d);
        self.advance(11);
    }

    #[inline(always)]
    fn write_op_u16x3_u32(&mut self, op: u8, a: u16, b: u16, c: u16, d: u32) {
        self.write_u8_at(0, op);
        self.write_u16_at(1, a);
        self.write_u16_at(3, b);
        self.write_u16_at(5, c);
        self.write_u32_at(7, d);
        self.advance(11);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeErr {
    Eof,
    InvalidMagic,
    UnsupportedVersion(u32),
    InvalidUtf8,
    UnknownConstTag(u8),
    UnknownOpcode(u8),
}

impl DecodeErr {
    #[cold]
    #[inline(never)]
    fn into_string(self) -> String {
        match self {
            Self::Eof => "unexpected EOF in .sjec stream".to_owned(),
            Self::InvalidMagic => "invalid .sjec magic header".to_owned(),
            Self::UnsupportedVersion(version) => {
                format!("unsupported .sjec format version {version}")
            }
            Self::InvalidUtf8 => "invalid UTF-8 in .sjec string pool".to_owned(),
            Self::UnknownConstTag(tag) => format!("unknown constant tag {tag}"),
            Self::UnknownOpcode(op) => format!("unknown instruction opcode {op}"),
        }
    }
}

struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    #[inline(always)]
    fn read_chunk<const N: usize>(&mut self) -> Result<&'a [u8; N], DecodeErr> {
        let (head, tail) = self.rest.split_first_chunk::<N>().ok_or(DecodeErr::Eof)?;
        self.rest = tail;
        Ok(head)
    }

    #[inline(always)]
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], DecodeErr> {
        let (head, tail) = self.rest.split_at_checked(n).ok_or(DecodeErr::Eof)?;
        self.rest = tail;
        Ok(head)
    }

    #[inline(always)]
    fn read_u32(&mut self) -> Result<u32, DecodeErr> {
        Ok(u32::from_le_bytes(*self.read_chunk::<4>()?))
    }

    #[inline(always)]
    fn read_table<const STRIDE: usize>(
        &mut self,
        count: usize,
    ) -> Result<&'a [[u8; STRIDE]], DecodeErr> {
        let byte_len = count.checked_mul(STRIDE).ok_or(DecodeErr::Eof)?;
        let bytes = self.read_bytes(byte_len)?;
        let (chunks, remainder) = bytes.as_chunks::<STRIDE>();
        debug_assert!(remainder.is_empty());
        Ok(chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_source;

    fn assert_module_roundtrip(module: &CompiledModule) {
        let encoded = encode_module(module);
        let decoded = decode_module(&encoded).unwrap();
        let reencoded = encode_module(&decoded);
        assert_eq!(encoded, reencoded);
        assert_eq!(decoded.strings, module.strings);
        assert_eq!(decoded.constants, module.constants);
        assert_eq!(decoded.template_sites, module.template_sites);
        assert_eq!(decoded.module_deps, module.module_deps);
        assert_eq!(decoded.functions.len(), module.functions.len());
        for (dec, orig) in decoded.functions.iter().zip(&module.functions) {
            assert_eq!(dec.name_str, orig.name_str);
            assert_eq!(dec.arity, orig.arity);
            assert_eq!(dec.has_rest, orig.has_rest);
            assert_eq!(dec.is_arrow, orig.is_arrow);
            assert_eq!(dec.is_generator, orig.is_generator);
            assert_eq!(dec.is_async, orig.is_async);
            assert_eq!(dec.uses_arguments, orig.uses_arguments);
            assert_eq!(dec.num_regs, orig.num_regs);
            assert_eq!(dec.num_local_cells, orig.num_local_cells);
            assert_eq!(dec.captured_params, orig.captured_params);
            assert_eq!(dec.upvalues, orig.upvalues);
            assert_eq!(dec.ic_count, orig.ic_count);
            assert_eq!(dec.handlers, orig.handlers);
            assert_eq!(dec.return_handlers, orig.return_handlers);
            assert_eq!(dec.code, orig.code);
        }
    }

    fn minimal_function(code: Vec<Instr>) -> FunctionProto {
        FunctionProto {
            name_str: 0,
            arity: 2,
            has_rest: true,
            is_arrow: false,
            is_generator: true,
            is_async: true,
            uses_arguments: true,
            num_regs: 16,
            num_local_cells: 3,
            captured_params: vec![(0, 1), (2, 2)],
            upvalues: vec![
                UpvalueDesc {
                    is_local: true,
                    index: 0,
                },
                UpvalueDesc {
                    is_local: false,
                    index: 4,
                },
            ],
            ic_count: 5,
            handlers: vec![ExceptionHandler {
                try_start: 1,
                try_end: 8,
                catch_pc: 9,
                catch_reg: 3,
            }],
            return_handlers: vec![ReturnHandler {
                try_start: 2,
                try_end: 7,
                handler_pc: 10,
                ret_reg: 4,
            }],
            code,
        }
    }

    fn all_instr_variants() -> Vec<Instr> {
        vec![
            Instr::LoadConst { dst: 1, idx: 2 },
            Instr::LoadInt { dst: 3, imm: -42 },
            Instr::LoadUndef { dst: 4 },
            Instr::LoadNull { dst: 5 },
            Instr::LoadTrue { dst: 6 },
            Instr::LoadFalse { dst: 7 },
            Instr::LoadThis { dst: 8 },
            Instr::Move { dst: 9, src: 10 },
            Instr::GetGlobal { dst: 11, name: 12 },
            Instr::SetGlobal { name: 13, src: 14 },
            Instr::GetUpval { dst: 15, idx: 16 },
            Instr::SetUpval { idx: 17, src: 18 },
            Instr::GetLocalCell { dst: 19, slot: 20 },
            Instr::SetLocalCell { slot: 21, src: 22 },
            Instr::Add {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::AddIntImm {
                dst: 1,
                lhs: 2,
                imm: -3,
            },
            Instr::Sub {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::SubIntImm {
                dst: 1,
                lhs: 2,
                imm: -4,
            },
            Instr::Mul {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Div {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Rem {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Pow {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Neg { dst: 1, src: 2 },
            Instr::BitNot { dst: 1, src: 2 },
            Instr::BitAnd {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::BitOr {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::BitXor {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Shl {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Shr {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Ushr {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Inc { reg: 7 },
            Instr::Dec { reg: 8 },
            Instr::ToNumber { dst: 1, src: 2 },
            Instr::Not { dst: 1, src: 2 },
            Instr::TypeOf { dst: 1, src: 2 },
            Instr::StrictEq {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::StrictNe {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Eq {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Ne {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Lt {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Le {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Gt {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Ge {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::In {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::InstanceOf {
                dst: 1,
                lhs: 2,
                rhs: 3,
            },
            Instr::Jump { target: 99 },
            Instr::JumpIfFalse {
                cond: 1,
                target: 100,
            },
            Instr::JumpIfTrue {
                cond: 2,
                target: 101,
            },
            Instr::JumpIfNullish {
                val: 3,
                target: 102,
            },
            Instr::JumpIfNotNullish {
                val: 4,
                target: 103,
            },
            Instr::LtJumpFalse {
                lhs: 1,
                rhs: 2,
                target: 104,
            },
            Instr::LeJumpFalse {
                lhs: 1,
                rhs: 2,
                target: 105,
            },
            Instr::LtIntImmJumpFalse {
                lhs: 1,
                imm: -5,
                target: 106,
            },
            Instr::NewObject { dst: 1, cap: 8 },
            Instr::NewArray {
                dst: 1,
                start: 2,
                count: 3,
            },
            Instr::ArrayPush { arr: 1, val: 2 },
            Instr::ArraySpread { arr: 1, src: 2 },
            Instr::ObjectSpread { obj: 1, src: 2 },
            Instr::GetProp {
                dst: 1,
                obj: 2,
                key: 300,
                ic: 400,
            },
            Instr::SetProp {
                obj: 1,
                key: 301,
                val: 2,
                ic: 401,
            },
            Instr::GetElem {
                dst: 1,
                obj: 2,
                key: 3,
            },
            Instr::SetElem {
                obj: 1,
                key: 2,
                val: 3,
            },
            Instr::DeleteElem {
                dst: 1,
                obj: 2,
                key: 3,
            },
            Instr::ObjectKeys { dst: 1, obj: 2 },
            Instr::SetProto { obj: 1, proto: 2 },
            Instr::MakeClosure {
                dst: 1,
                proto_id: 500,
            },
            Instr::Call {
                dst: 1,
                callee: 2,
                args_start: 3,
                argc: 4,
            },
            Instr::CallMethod {
                dst: 1,
                obj: 2,
                key: 600,
                args_start: 3,
                argc: 4,
                ic: 700,
            },
            Instr::CallKnown {
                dst: 1,
                proto_id: 601,
                args_start: 2,
                argc: 3,
            },
            Instr::CallSpread {
                dst: 1,
                callee: 2,
                this_reg: 3,
                args_arr: 4,
            },
            Instr::Construct {
                dst: 1,
                callee: 2,
                args_start: 3,
                argc: 4,
            },
            Instr::Return { val: 1 },
            Instr::Throw { val: 2 },
            Instr::Nop,
            Instr::DefineAccessor {
                obj: 1,
                key: 2,
                func: 3,
                is_setter: true,
            },
            Instr::ToString { dst: 1, src: 2 },
            Instr::GetGlobalOrUndef { dst: 1, name: 800 },
            Instr::ReboxLocalCell { slot: 9 },
            Instr::LoadNewTarget { dst: 10 },
            Instr::LoadArguments { dst: 11 },
            Instr::FreezeObject { obj: 12 },
            Instr::SetHomeObject { func: 1, home: 2 },
            Instr::SetSuperCtor {
                func: 1,
                super_ctor: 2,
            },
            Instr::SetFieldInit {
                func: 1,
                init_fn: 2,
            },
            Instr::SuperCall {
                dst: 1,
                args_start: 2,
                argc: 3,
            },
            Instr::GetSuperProp { dst: 1, key: 801 },
            Instr::GetSuperElem { dst: 1, key: 2 },
            Instr::DefinePrivate {
                obj: 1,
                brand: 2,
                slot_id: 802,
                val: 3,
                kind: 2,
            },
            Instr::GetPrivate {
                dst: 1,
                obj: 2,
                brand: 3,
                slot_id: 803,
            },
            Instr::SetPrivate {
                obj: 1,
                brand: 2,
                slot_id: 804,
                val: 3,
            },
            Instr::HasPrivate {
                dst: 1,
                obj: 2,
                brand: 3,
                slot_id: 805,
            },
            Instr::PushWith { obj: 1 },
            Instr::PopWith,
            Instr::GetWithVar {
                dst: 1,
                name: 806,
                limit: 2,
                has_lexical: true,
            },
            Instr::SetWithVar {
                handled: 1,
                name: 807,
                src: 2,
                limit: 3,
            },
            Instr::Dispose {
                reg: 1,
                is_async: true,
            },
            Instr::ThrowTypeError { msg: 808 },
            Instr::CallWithThis {
                dst: 1,
                callee: 2,
                this_reg: 3,
                args_start: 4,
                argc: 5,
            },
            Instr::GetIterator {
                dst: 1,
                src: 2,
                is_async: true,
            },
            Instr::IterStep {
                dst_val: 1,
                dst_done: 2,
                iter: 3,
            },
            Instr::IterClose { iter: 4 },
            Instr::Yield { dst: 1, val: 2 },
            Instr::Await { dst: 1, val: 2 },
            Instr::NewRegExp {
                dst: 1,
                pattern: 809,
                flags: 810,
            },
            Instr::ImportModule {
                dst: 1,
                spec: 811,
                is_json: true,
            },
            Instr::DynamicImport {
                dst: 1,
                spec: 2,
                opts: 3,
            },
            Instr::LoadImportMeta { dst: 1 },
            Instr::ExportBinding { name: 812, val: 2 },
            Instr::ExportStar { ns: 3 },
            Instr::ReexportBinding {
                name: 813,
                ns: 4,
                src_name: 814,
            },
            Instr::DefineOwnProp {
                obj: 1,
                key: 815,
                val: 2,
            },
            Instr::DefineDataProp {
                obj: 1,
                key: 2,
                val: 3,
            },
            Instr::ToPropKey { dst: 1, src: 2 },
            Instr::AllocPrivateBrand { dst: 5 },
            Instr::GetTemplateObject {
                dst: 1,
                site_id: 816,
            },
            Instr::MakeSuppressedError {
                dst: 1,
                error: 2,
                suppressed: 3,
            },
        ]
    }

    fn encode_single_instr(instr: Instr) -> Vec<u8> {
        let mut raw = [MaybeUninit::<u8>::uninit(); MAX_INSTR_BYTES];
        let len = {
            let mut w = BufWriter::new(&mut raw);
            encode_instr(&mut w, instr);
            w.written()
        };
        raw[..len]
            .iter()
            .map(|b| unsafe { b.assume_init() })
            .collect()
    }

    fn decode_tail(instr: Instr) -> (Result<Instr, DecodeErr>, usize, Result<Instr, DecodeErr>) {
        let bytes = encode_single_instr(instr);
        let mut cur = Reader { rest: &bytes };
        let decoded = decode_instr_tail(&mut cur);
        let remaining = cur.rest.len();
        let mut trunc = Reader {
            rest: &bytes[..bytes.len() - 1],
        };
        let truncated = decode_instr_tail(&mut trunc);
        (decoded, remaining, truncated)
    }

    fn encode_single_function(func: &FunctionProto) -> Vec<u8> {
        let mut raw = vec![MaybeUninit::<u8>::uninit(); FUNC_MIN_BYTES + 256];
        let len = {
            let mut w = BufWriter::new(&mut raw);
            encode_function(&mut w, func);
            w.written()
        };
        raw[..len]
            .iter()
            .map(|b| unsafe { b.assume_init() })
            .collect()
    }

    #[test]
    fn roundtrip_benchmark_fixtures() {
        let fib = compile_source(
            include_str!("../../../tasks/benchmark/fixtures/fib.js"),
            "fib.js",
        )
        .unwrap();
        assert_module_roundtrip(&fib);

        let loops = compile_source(
            include_str!("../../../tasks/benchmark/fixtures/loops.js"),
            "loops.js",
        )
        .unwrap();
        assert_module_roundtrip(&loops);

        let objects = compile_source(
            include_str!("../../../tasks/benchmark/fixtures/objects.js"),
            "objects.js",
        )
        .unwrap();
        assert_module_roundtrip(&objects);

        let strings = compile_source(
            include_str!("../../../tasks/benchmark/fixtures/strings.js"),
            "strings.js",
        )
        .unwrap();
        assert_module_roundtrip(&strings);
    }

    #[test]
    fn roundtrip_all_instructions_and_tail_fallback() {
        let mut code = all_instr_variants();
        code.push(Instr::CallMethod {
            dst: 9,
            obj: 8,
            key: 0x1234_5678,
            args_start: 7,
            argc: 6,
            ic: 0x9abc_def0,
        });
        let module = CompiledModule {
            strings: vec!["".to_owned(), "fn".to_owned(), "utf8-日本語".to_owned()],
            constants: vec![
                ConstValue::Int(-123),
                ConstValue::Float(3.5),
                ConstValue::Str(1),
                ConstValue::Bool(true),
                ConstValue::Bool(false),
                ConstValue::Null,
                ConstValue::Undefined,
                ConstValue::BigInt(2),
            ],
            functions: vec![minimal_function(code)],
            template_sites: vec![(vec![0, 1], vec![1, 2])],
            module_deps: vec![
                ModuleDep {
                    spec: 1,
                    is_json: false,
                },
                ModuleDep {
                    spec: 2,
                    is_json: true,
                },
            ],
        };
        assert_module_roundtrip(&module);

        let tail_call_method = Instr::CallMethod {
            dst: 1,
            obj: 2,
            key: 3,
            args_start: 4,
            argc: 5,
            ic: 6,
        };
        let tail_module = CompiledModule {
            strings: vec![],
            constants: vec![],
            functions: vec![minimal_function(vec![tail_call_method])],
            template_sites: vec![],
            module_deps: vec![],
        };
        assert_module_roundtrip(&tail_module);

        // Exercise `decode_instr_tail` directly on every instruction variant with zero trailing bytes
        // and verify single-byte truncation returns EOF.
        let instr = Instr::LoadConst { dst: 1, idx: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadInt { dst: 3, imm: -42 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadUndef { dst: 4 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadNull { dst: 5 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadTrue { dst: 6 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadFalse { dst: 7 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadThis { dst: 8 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Move { dst: 9, src: 10 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetGlobal { dst: 11, name: 12 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetGlobal { name: 13, src: 14 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetUpval { dst: 15, idx: 16 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetUpval { idx: 17, src: 18 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetLocalCell { dst: 19, slot: 20 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetLocalCell { slot: 21, src: 22 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Add {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::AddIntImm {
            dst: 1,
            lhs: 2,
            imm: -3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Sub {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SubIntImm {
            dst: 1,
            lhs: 2,
            imm: -4,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Mul {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Div {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Rem {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Pow {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Neg { dst: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::BitNot { dst: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::BitAnd {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::BitOr {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::BitXor {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Shl {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Shr {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Ushr {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Inc { reg: 7 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Dec { reg: 8 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ToNumber { dst: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Not { dst: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::TypeOf { dst: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::StrictEq {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::StrictNe {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Eq {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Ne {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Lt {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Le {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Gt {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Ge {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::In {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::InstanceOf {
            dst: 1,
            lhs: 2,
            rhs: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Jump { target: 99 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::JumpIfFalse {
            cond: 1,
            target: 100,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::JumpIfTrue {
            cond: 2,
            target: 101,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::JumpIfNullish {
            val: 3,
            target: 102,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::JumpIfNotNullish {
            val: 4,
            target: 103,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LtJumpFalse {
            lhs: 1,
            rhs: 2,
            target: 104,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LeJumpFalse {
            lhs: 1,
            rhs: 2,
            target: 105,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LtIntImmJumpFalse {
            lhs: 1,
            imm: -5,
            target: 106,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::NewObject { dst: 1, cap: 8 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::NewArray {
            dst: 1,
            start: 2,
            count: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ArrayPush { arr: 1, val: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ArraySpread { arr: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ObjectSpread { obj: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetProp {
            dst: 1,
            obj: 2,
            key: 300,
            ic: 400,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetProp {
            obj: 1,
            key: 301,
            val: 2,
            ic: 401,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetElem {
            dst: 1,
            obj: 2,
            key: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetElem {
            obj: 1,
            key: 2,
            val: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::DeleteElem {
            dst: 1,
            obj: 2,
            key: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ObjectKeys { dst: 1, obj: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetProto { obj: 1, proto: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::MakeClosure {
            dst: 1,
            proto_id: 500,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Call {
            dst: 1,
            callee: 2,
            args_start: 3,
            argc: 4,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::CallMethod {
            dst: 1,
            obj: 2,
            key: 600,
            args_start: 3,
            argc: 4,
            ic: 700,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::CallKnown {
            dst: 1,
            proto_id: 601,
            args_start: 2,
            argc: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::CallSpread {
            dst: 1,
            callee: 2,
            this_reg: 3,
            args_arr: 4,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Construct {
            dst: 1,
            callee: 2,
            args_start: 3,
            argc: 4,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Return { val: 1 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Throw { val: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Nop;
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::DefineAccessor {
            obj: 1,
            key: 2,
            func: 3,
            is_setter: true,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ToString { dst: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetGlobalOrUndef { dst: 1, name: 800 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ReboxLocalCell { slot: 9 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadNewTarget { dst: 10 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadArguments { dst: 11 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::FreezeObject { obj: 12 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetHomeObject { func: 1, home: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetSuperCtor {
            func: 1,
            super_ctor: 2,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetFieldInit {
            func: 1,
            init_fn: 2,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SuperCall {
            dst: 1,
            args_start: 2,
            argc: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetSuperProp { dst: 1, key: 801 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetSuperElem { dst: 1, key: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::DefinePrivate {
            obj: 1,
            brand: 2,
            slot_id: 802,
            val: 3,
            kind: 2,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetPrivate {
            dst: 1,
            obj: 2,
            brand: 3,
            slot_id: 803,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetPrivate {
            obj: 1,
            brand: 2,
            slot_id: 804,
            val: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::HasPrivate {
            dst: 1,
            obj: 2,
            brand: 3,
            slot_id: 805,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::PushWith { obj: 1 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::PopWith;
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetWithVar {
            dst: 1,
            name: 806,
            limit: 2,
            has_lexical: true,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetWithVar {
            handled: 1,
            name: 807,
            src: 2,
            limit: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Dispose {
            reg: 1,
            is_async: true,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ThrowTypeError { msg: 808 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::CallWithThis {
            dst: 1,
            callee: 2,
            this_reg: 3,
            args_start: 4,
            argc: 5,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetIterator {
            dst: 1,
            src: 2,
            is_async: true,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::IterStep {
            dst_val: 1,
            dst_done: 2,
            iter: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::IterClose { iter: 4 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Yield { dst: 1, val: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::Await { dst: 1, val: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::NewRegExp {
            dst: 1,
            pattern: 809,
            flags: 810,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ImportModule {
            dst: 1,
            spec: 811,
            is_json: true,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::DynamicImport {
            dst: 1,
            spec: 2,
            opts: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::LoadImportMeta { dst: 1 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ExportBinding { name: 812, val: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ExportStar { ns: 3 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ReexportBinding {
            name: 813,
            ns: 4,
            src_name: 814,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::DefineOwnProp {
            obj: 1,
            key: 815,
            val: 2,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::DefineDataProp {
            obj: 1,
            key: 2,
            val: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ToPropKey { dst: 1, src: 2 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::AllocPrivateBrand { dst: 5 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetTemplateObject {
            dst: 1,
            site_id: 816,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::MakeSuppressedError {
            dst: 1,
            error: 2,
            suppressed: 3,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        // Exercise `decode_function` directly with `CallMethod` at the exact end of the buffer.
        let func = minimal_function(vec![tail_call_method]);
        let func_bytes = encode_single_function(&func);
        let mut cur = Reader { rest: &func_bytes };
        let dec = decode_function(&mut cur).unwrap();
        assert_eq!(dec.code, func.code);
        assert!(cur.rest.is_empty());

        let mut trunc_func = Reader {
            rest: &func_bytes[..func_bytes.len() - 1],
        };
        assert_eq!(
            decode_function(&mut trunc_func).unwrap_err(),
            DecodeErr::Eof
        );
    }

    fn module_header_prefix() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes
    }

    fn module_with_string_bytes(raw: &[u8]) -> Vec<u8> {
        let mut bytes = module_header_prefix();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        bytes.extend_from_slice(raw);
        bytes
    }

    fn module_with_const_tag(tag: u8) -> Vec<u8> {
        let mut bytes = module_header_prefix();
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.push(tag);
        bytes
    }

    fn module_with_single_function_code(code_len: u32, code_bytes: &[u8]) -> Vec<u8> {
        let mut bytes = module_header_prefix();
        bytes.extend_from_slice(&0u32.to_le_bytes()); // strings
        bytes.extend_from_slice(&0u32.to_le_bytes()); // constants
        bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 function
        bytes.extend_from_slice(&[0u8; FUNC_HEADER_BYTES]); // fixed header
        bytes.extend_from_slice(&0u32.to_le_bytes()); // captured_params
        bytes.extend_from_slice(&0u32.to_le_bytes()); // upvalues
        bytes.extend_from_slice(&0u32.to_le_bytes()); // handlers
        bytes.extend_from_slice(&0u32.to_le_bytes()); // return_handlers
        bytes.extend_from_slice(&code_len.to_le_bytes());
        bytes.extend_from_slice(code_bytes);
        bytes
    }

    fn decode_rejection(bytes: &[u8]) -> (Result<(), DecodeErr>, bool) {
        (
            decode_module_inner(bytes).map(|_| ()),
            decode_module(bytes).is_err(),
        )
    }

    #[test]
    fn rejects_corrupt_and_truncated_inputs() {
        let res = decode_rejection(b"XXXX\x01\x00\x00\x00");
        assert_eq!(res, (Err(DecodeErr::InvalidMagic), true));

        let res = decode_rejection(b"SJEC\x02\x00\x00\x00");
        assert_eq!(res, (Err(DecodeErr::UnsupportedVersion(2)), true));

        let res = decode_rejection(b"SJE");
        assert_eq!(res, (Err(DecodeErr::Eof), true));

        let res = decode_rejection(b"SJEC\x01\x00");
        assert_eq!(res, (Err(DecodeErr::Eof), true));

        // Invalid UTF-8 in string pool
        let res = decode_rejection(&module_with_string_bytes(&[0xff, 0xfe]));
        assert_eq!(res, (Err(DecodeErr::InvalidUtf8), true));

        // Unknown constant tag
        let res = decode_rejection(&module_with_const_tag(99));
        assert_eq!(res, (Err(DecodeErr::UnknownConstTag(99)), true));

        // Huge corrupt code_len must return EOF without OOMing
        let res = decode_rejection(&module_with_single_function_code(u32::MAX, &[]));
        assert_eq!(res, (Err(DecodeErr::Eof), true));

        // Unknown opcode
        let res = decode_rejection(&module_with_single_function_code(1, &[250]));
        assert_eq!(res, (Err(DecodeErr::UnknownOpcode(250)), true));

        // Every prefix truncation of a valid module returns Err without panicking
        let valid = encode_module(
            &compile_source("function f(x) { return x + 1; }\nf(2);", "t.js").unwrap(),
        );
        for cut in 0..valid.len() {
            assert_eq!(decode_rejection(&valid[..cut]), (Err(DecodeErr::Eof), true));
        }
    }
}
