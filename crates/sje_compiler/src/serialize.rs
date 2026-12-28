//! Compact deterministic binary serialization for `.sjec` AOT bytecode modules.

use std::{
    hint::cold_path,
    marker::PhantomData,
    mem::{ManuallyDrop, MaybeUninit},
    num::NonZeroUsize,
    ptr,
};

use crate::ir::{
    CompiledModule, ConstValue, ExceptionHandler, FunctionProto, Instr, MODULE_NAME_ALL,
    MODULE_NAME_DEFERRED, ModuleDep, ModuleImportEntry, ModuleIndirectExport, ModuleLocalExport,
    ModuleRecord, ReturnHandler, SourceRange, UpvalueDesc,
};
use crate::validate::{
    CodeBounds, DeferredProtos, RareBounds, args_max_reg, is_valid_bigint_const,
    is_valid_import_name, is_valid_utf16_const, opt_reg_max, regs_max_reg,
};

const MAGIC: &[u8; 4] = b"SJEC";
const FORMAT_VERSION: u32 = 6;
const FILE_HEADER: u64 = (u32::from_le_bytes(*MAGIC) as u64) | ((FORMAT_VERSION as u64) << 32);
const HEADER_BYTES: usize = 8;
const MAGIC_AND_VERSION: [u8; HEADER_BYTES] = [
    MAGIC[0],
    MAGIC[1],
    MAGIC[2],
    MAGIC[3],
    FORMAT_VERSION.to_le_bytes()[0],
    FORMAT_VERSION.to_le_bytes()[1],
    FORMAT_VERSION.to_le_bytes()[2],
    FORMAT_VERSION.to_le_bytes()[3],
];
const BUF_SLACK_BYTES: usize = 16;
const SECTION_COUNT_BYTES: usize = 4 * 5;
const MAX_CONST_BYTES: usize = 9;
const MAX_INSTR_BYTES: usize = 17;
const FAST_TAIL_MARGIN: usize = 11;
const FUNC_HEADER_BYTES: usize = 21;
/// Bit of the function header byte 6 that holds `FunctionProto::has_rest`.
const HAS_REST_BIT: u8 = 1;
/// Bit of the function header byte 6 that holds `FunctionProto::strict`.
const HAS_REST_STRICT_BIT: u8 = 2;
/// Bit of the function header byte 6 that holds `FunctionProto::is_method`.
const IS_METHOD_BIT: u8 = 4;
/// Bit of the function header byte 6 that holds `FunctionProto::is_class_constructor`.
const IS_CLASS_CONSTRUCTOR_BIT: u8 = 8;
const FUNC_MIN_BYTES: usize = FUNC_HEADER_BYTES + 4 * 5;
const CAPTURED_PARAM_BYTES: usize = 4;
const UPVALUE_BYTES: usize = 3;
const HANDLER_BYTES: usize = 14;
const TEMPLATE_SITE_MIN_BYTES: usize = 8;
const MODULE_DEP_BYTES: usize = 5;
const MODULE_RECORD_COUNT_BYTES: usize = 4 * 4;
const MODULE_IMPORT_BYTES: usize = 8;
const MODULE_LOCAL_EXPORT_BYTES: usize = 8;
const MODULE_INDIRECT_EXPORT_BYTES: usize = 12;
const MODULE_STAR_EXPORT_BYTES: usize = 4;
/// Size of the source range of one function in the source section.
const SOURCE_RANGE_BYTES: usize = 8;

/// Serializes a compiled module into the `.sjec` binary format.
pub fn encode_module(module: &CompiledModule) -> Vec<u8> {
    let max_len = max_encoded_len(module);
    let cap = max_len
        .checked_add(BUF_SLACK_BYTES)
        .expect("encoded .sjec module size overflow");
    let mut out = Vec::<u8>::with_capacity(cap);
    let written = {
        let mut w = BufWriter::new(out.spare_capacity_mut());
        w.write_packed_u64(FILE_HEADER, HEADER_BYTES);

        // String pool
        w.write_strings(&module.strings);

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
                    w.write_u16_at(0, 3u16 | (u16::from(b) << 8));
                    w.advance(2);
                }
                ConstValue::Null => w.write_u8(4),
                ConstValue::Undefined => w.write_u8(5),
                ConstValue::BigInt(idx) => w.write_op_u32(6, idx),
                ConstValue::Utf16(idx) => w.write_op_u32(7, idx),
            }
        }

        // Functions
        w.write_u32(module.functions.len() as u32);
        for func in &module.functions {
            encode_function(&mut w, func);
        }

        // Source text of the module and the source range of each function
        w.write_u32(module.source.len() as u32);
        w.write_bytes(module.source.as_bytes());
        if !module.source.is_empty() {
            for func in &module.functions {
                w.write_packed_u64(
                    (func.source.start as u64) | ((func.source.end as u64) << 32),
                    SOURCE_RANGE_BYTES,
                );
            }
        }

        // Tagged template sites, static ES module dependencies, and the module record
        if (module.template_sites.len() | module.module_deps.len()) == 0 {
            w.write_packed_u64(0, 8);
        } else {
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

            w.write_u32(module.module_deps.len() as u32);
            for &dep in &module.module_deps {
                w.write_packed_u64(
                    (dep.spec as u64) | (u64::from(module_dep_flags(dep)) << 32),
                    MODULE_DEP_BYTES,
                );
            }
        }
        encode_module_record(&mut w, &module.module_record);

        w.written()
    };

    debug_assert!(written <= max_len);
    // SAFETY: `BufWriter` initialized `written` contiguous bytes starting at `out.as_mut_ptr()`,
    // and `written <= max_len < cap <= out.capacity()`.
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
    len = add(len, 4);
    len = add(len, module.source.len());
    len = add(len, mul(module.functions.len(), SOURCE_RANGE_BYTES));

    for (cooked, raw) in &module.template_sites {
        len = add(len, TEMPLATE_SITE_MIN_BYTES);
        len = add(len, mul(cooked.len(), 4));
        len = add(len, mul(raw.len(), 4));
    }

    len = add(len, mul(module.module_deps.len(), MODULE_DEP_BYTES));
    let record = &module.module_record;
    len = add(len, MODULE_RECORD_COUNT_BYTES);
    len = add(len, mul(record.imports.len(), MODULE_IMPORT_BYTES));
    len = add(
        len,
        mul(record.local_exports.len(), MODULE_LOCAL_EXPORT_BYTES),
    );
    len = add(
        len,
        mul(record.indirect_exports.len(), MODULE_INDIRECT_EXPORT_BYTES),
    );
    len = add(
        len,
        mul(record.star_exports.len(), MODULE_STAR_EXPORT_BYTES),
    );
    len = add(len, MODULE_RECORD_FLAGS_BYTES);
    len
}

/// Size of the flag word after the module record tables.
const MODULE_RECORD_FLAGS_BYTES: usize = 4;
/// Module record flag: the module has a top-level `await`.
const MODULE_RECORD_TLA_BIT: u32 = 1;

/// Flag bit of a module dependency and of `ImportModule`: the import has
/// `with { type: "json" }`.
const IMPORT_JSON_BIT: u8 = 1;
/// Flag bit of a module dependency and of `ImportModule`: the import is in the defer phase.
const IMPORT_DEFER_BIT: u8 = 2;

/// Returns the flag byte of a static import with these attributes.
fn import_flags(is_json: bool, is_defer: bool) -> u8 {
    (if is_json { IMPORT_JSON_BIT } else { 0 }) | (if is_defer { IMPORT_DEFER_BIT } else { 0 })
}

fn module_dep_flags(dep: ModuleDep) -> u8 {
    import_flags(dep.is_json, dep.is_defer)
}

fn encode_module_record(w: &mut BufWriter<'_>, record: &ModuleRecord) {
    w.write_u32(record.imports.len() as u32);
    for entry in &record.imports {
        w.write_u32(entry.request);
        w.write_u32(entry.import_name);
    }
    w.write_u32(record.local_exports.len() as u32);
    for entry in &record.local_exports {
        w.write_u32(entry.export_name);
        w.write_u32(entry.local_name);
    }
    w.write_u32(record.indirect_exports.len() as u32);
    for entry in &record.indirect_exports {
        w.write_u32(entry.export_name);
        w.write_u32(entry.request);
        w.write_u32(entry.import_name);
    }
    w.write_u32(record.star_exports.len() as u32);
    for &request in &record.star_exports {
        w.write_u32(request);
    }
    w.write_u32(if record.has_top_level_await {
        MODULE_RECORD_TLA_BIT
    } else {
        0
    });
}

/// Deserializes a `.sjec` binary artifact back into a `CompiledModule`.
///
/// Besides the wire structure, it checks that every constant, table entry, and instruction
/// operand refers to an entry that exists, so a corrupt artifact is an error and not a panic
/// when the module runs.
pub fn decode_module(bytes: &[u8]) -> Result<CompiledModule, String> {
    decode_module_inner::<true>(bytes).map_err(DecodeErr::into_string)
}

/// Cross-function validation state threaded through function decoding when `VALIDATE` is true.
struct DecodeValidateCtx<'a> {
    strings_len: usize,
    constants_len: usize,
    fn_count: usize,
    any_upvalues: &'a mut bool,
    max_template_site: &'a mut i64,
    deferred_protos: &'a mut DeferredProtos,
}

fn decode_module_inner<const VALIDATE: bool>(bytes: &[u8]) -> Result<CompiledModule, DecodeErr> {
    let mut cur = Reader { rest: bytes };
    if let Some((hdr, tail)) = cur.rest.split_first_chunk::<HEADER_BYTES>()
        && *hdr == MAGIC_AND_VERSION
    {
        cur.rest = tail;
    } else {
        return Err(decode_header_err(&mut cur));
    }

    let strings = decode_string_pool(&mut cur)?;

    let const_count = cur.read_u32()? as usize;
    if cur.rest.len() < const_count {
        return Err(DecodeErr::Eof);
    }
    let constants = if const_count == 0 {
        Vec::new()
    } else {
        const { assert!(!std::mem::needs_drop::<ConstValue>()) };
        let mut constants = Vec::<ConstValue>::with_capacity(const_count);
        let start = cur.rest.as_ptr();
        let mut p = start;
        // SAFETY: `cur.rest.len()` bytes starting at `start` are within one allocation.
        let end = unsafe { start.add(cur.rest.len()) };
        let mut dst = constants.as_mut_ptr();
        // SAFETY: `constants` has capacity >= `const_count`.
        let dst_end = unsafe { dst.add(const_count) };
        let mut max_const_str: i64 = -1;

        if cur.rest.len() >= MAX_CONST_BYTES {
            // SAFETY: `cur.rest.len() >= MAX_CONST_BYTES`, so `end.sub(MAX_CONST_BYTES) >= start`.
            let fast_end = unsafe { end.sub(MAX_CONST_BYTES) };
            while dst < dst_end && p <= fast_end {
                // SAFETY: `p <= end - MAX_CONST_BYTES` guarantees `MAX_CONST_BYTES` readable bytes,
                // and `dst < dst_end` points into `constants`'s spare capacity.
                let buf = unsafe { &*p.cast::<[u8; MAX_CONST_BYTES]>() };
                let len = unsafe {
                    decode_const_into::<VALIDATE>(buf, dst, &strings, &mut max_const_str)?
                };
                debug_assert!(len <= MAX_CONST_BYTES);
                // SAFETY: `p <= end - MAX_CONST_BYTES` and `len <= MAX_CONST_BYTES`, so `p.add(len) <= end`.
                p = unsafe { p.add(len) };
                // SAFETY: `dst < dst_end`, so `dst.add(1) <= dst_end`.
                dst = unsafe { dst.add(1) };
            }
        }

        // SAFETY: `p` is within `start..=end`.
        let consumed = unsafe { p.offset_from(start) as usize };
        // SAFETY: `consumed <= cur.rest.len()`.
        cur.rest = unsafe { cur.rest.get_unchecked(consumed..) };

        while dst < dst_end {
            let val = decode_const_tail::<VALIDATE>(&mut cur, &strings, &mut max_const_str)?;
            // SAFETY: `dst < dst_end` points into `constants`'s spare capacity.
            unsafe {
                dst.write(val);
                dst = dst.add(1);
            }
        }
        if VALIDATE && max_const_str >= strings.len() as i64 {
            cold_path();
            return Err(DecodeErr::Invalid("string constant out of range"));
        }
        // SAFETY: All `const_count` elements were initialized above and `ConstValue: Copy`.
        unsafe {
            constants.set_len(const_count);
        }
        constants
    };

    let fn_count = cur.read_u32()? as usize;
    if VALIDATE && fn_count == 0 {
        cold_path();
        return Err(DecodeErr::Invalid("module has no entry function"));
    }
    if cur.rest.len() / FUNC_MIN_BYTES < fn_count {
        return Err(DecodeErr::Eof);
    }
    let mut any_upvalues = false;
    let mut max_template_site: i64 = -1;
    let mut deferred_protos = DeferredProtos::new();
    let functions = if fn_count == 0 {
        Vec::new()
    } else {
        let mut functions = Vec::<FunctionProto>::with_capacity(fn_count);
        let mut vctx = DecodeValidateCtx {
            strings_len: strings.len(),
            constants_len: constants.len(),
            fn_count,
            any_upvalues: &mut any_upvalues,
            max_template_site: &mut max_template_site,
            deferred_protos: &mut deferred_protos,
        };
        {
            let mut guard = InitGuard::new(&mut functions);
            let mut dst = guard.as_mut_ptr();
            while guard.len < fn_count {
                let fn_idx = guard.len as u32;
                // SAFETY: `guard.len < fn_count <= functions.capacity()`, so `dst` points into
                // `functions`'s spare capacity. `decode_function_into` only initializes `*dst` on
                // `Ok(())`, and incrementing `guard.len` immediately afterward ensures
                // `InitGuard::drop` commits all initialized `FunctionProto`s on error or unwind.
                unsafe {
                    decode_function_into::<VALIDATE>(&mut cur, dst, fn_idx, &mut vctx)?;
                    guard.len += 1;
                    dst = dst.add(1);
                }
            }
        }
        if VALIDATE && any_upvalues {
            deferred_protos
                .validate(&functions)
                .map_err(DecodeErr::Invalid)?;
        }
        functions
    };

    let (source, functions) = decode_source(&mut cur, functions)?;

    // Fast path for scripts and modules with no template sites, static dependencies, or module
    // record tables: 6 zero `u32` counts (24 bytes) followed by the 4-byte module record flags.
    let (template_sites, module_deps, module_record) = if let Some(tail_hdr) =
        cur.rest.first_chunk::<28>()
        && {
            // SAFETY: `tail_hdr` has length 28, so bytes `0..24` hold three `u64`s.
            let (w0, w1, w2) = unsafe {
                let base = tail_hdr.as_ptr();
                (
                    base.cast::<u64>().read_unaligned(),
                    base.add(8).cast::<u64>().read_unaligned(),
                    base.add(16).cast::<u64>().read_unaligned(),
                )
            };
            (w0 | w1 | w2) == 0
        } {
        let flags = u32::from_le_bytes([tail_hdr[24], tail_hdr[25], tail_hdr[26], tail_hdr[27]]);
        if VALIDATE && max_template_site >= 0 {
            cold_path();
            return Err(DecodeErr::Invalid("instruction operand out of range"));
        }
        (
            Vec::new(),
            Vec::new(),
            ModuleRecord {
                has_top_level_await: flags & MODULE_RECORD_TLA_BIT != 0,
                ..ModuleRecord::default()
            },
        )
    } else {
        let (template_sites, module_deps) = if let Some(counts) = cur.rest.first_chunk::<8>()
            && u64::from_ne_bytes(*counts) == 0
        {
            cur.read_bytes(8)?;
            (Vec::new(), Vec::new())
        } else {
            decode_template_sites_and_deps::<VALIDATE>(&mut cur, strings.len())?
        };
        if VALIDATE && max_template_site >= template_sites.len() as i64 {
            cold_path();
            return Err(DecodeErr::Invalid("instruction operand out of range"));
        }
        let module_record = decode_module_record::<VALIDATE>(&mut cur, strings.len())?;
        (template_sites, module_deps, module_record)
    };

    Ok(CompiledModule {
        source,
        module_record,
        strings,
        constants,
        functions,
        template_sites,
        module_deps,
    })
}

/// Decodes the source text of the module and sets the source range of each function.
fn decode_source(
    cur: &mut Reader<'_>,
    mut functions: Vec<FunctionProto>,
) -> Result<(String, Vec<FunctionProto>), DecodeErr> {
    let len = cur.read_u32()? as usize;
    if len == 0 {
        return Ok((String::new(), functions));
    }
    let raw = cur.read_bytes(len)?;
    if raw.is_ascii() {
        // SAFETY: Every byte in `raw` is `< 0x80`, which is valid UTF-8.
        let source = unsafe { String::from_utf8_unchecked(raw.to_vec()) };
        let ranges = cur.read_table::<SOURCE_RANGE_BYTES>(functions.len())?;
        for (func, bytes) in functions.iter_mut().zip(ranges) {
            let start = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let end = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            if start < end && (end as usize) > len {
                cold_path();
                return Err(DecodeErr::InvalidSourceRange);
            }
            func.source = SourceRange { start, end };
        }
        Ok((source, functions))
    } else {
        decode_non_ascii_source(cur, raw, functions)
    }
}

#[cold]
#[inline(never)]
fn decode_non_ascii_source(
    cur: &mut Reader<'_>,
    raw: &[u8],
    mut functions: Vec<FunctionProto>,
) -> Result<(String, Vec<FunctionProto>), DecodeErr> {
    let source = std::str::from_utf8(raw)
        .map_err(|_| DecodeErr::InvalidUtf8)?
        .to_owned();
    let ranges = cur.read_table::<SOURCE_RANGE_BYTES>(functions.len())?;
    for (func, bytes) in functions.iter_mut().zip(ranges) {
        let start = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let end = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let range = SourceRange { start, end };
        if !range.is_empty()
            && !(source.is_char_boundary(start as usize) && source.is_char_boundary(end as usize))
        {
            return Err(DecodeErr::InvalidSourceRange);
        }
        func.source = range;
    }
    Ok((source, functions))
}

#[cold]
#[inline(never)]
fn decode_header_err(cur: &mut Reader<'_>) -> DecodeErr {
    match cur.read_chunk::<4>() {
        Err(err) => err,
        Ok(magic) if magic != MAGIC => DecodeErr::InvalidMagic,
        Ok(_) => match cur.read_u32() {
            Err(err) => err,
            Ok(version) => DecodeErr::UnsupportedVersion(version),
        },
    }
}

fn decode_string_pool(cur: &mut Reader<'_>) -> Result<Vec<String>, DecodeErr> {
    let str_count = cur.read_u32()? as usize;
    if str_count == 0 {
        return Ok(Vec::new());
    }
    let mut rem = cur.rest.len();
    if rem / 4 < str_count {
        return Err(DecodeErr::Eof);
    }

    let mut strings = Vec::<String>::with_capacity(str_count);
    let mut p = cur.rest.as_ptr();
    {
        let mut guard = InitGuard::new(&mut strings);
        let mut dst = guard.as_mut_ptr();

        while guard.len < str_count {
            let Some(rem_after_len) = rem.checked_sub(4) else {
                return Err(DecodeErr::Eof);
            };
            // SAFETY: `rem >= 4`, so 4 bytes are readable at `p`.
            let n = u32::from_le(unsafe { p.cast::<u32>().read_unaligned() }) as usize;
            let Some(next_rem) = rem_after_len.checked_sub(n) else {
                return Err(DecodeErr::Eof);
            };
            rem = next_rem;
            // SAFETY: `rem_after_len` was valid, so `p.add(4)` stays within `cur.rest`.
            p = unsafe { p.add(4) };

            let s = if n == 0 {
                String::new()
            } else if n <= 16 {
                let mut buf = ManuallyDrop::new(Vec::<u8>::with_capacity(n));
                let cap = buf.capacity();
                let out = buf.as_mut_ptr();
                // SAFETY: `p..p + n` lies within `cur.rest` and `out..out + n` lies within `buf`'s
                // spare capacity. Each bucket performs in-bounds overlapping loads and stores
                // covering `0..n`, and testing bit 7 (`0x80`) of every copied byte guarantees
                // valid ASCII UTF-8.
                let is_ascii = unsafe {
                    if n >= 8 {
                        let lo = p.cast::<u64>().read_unaligned();
                        let hi = p.add(n - 8).cast::<u64>().read_unaligned();
                        out.cast::<u64>().write_unaligned(lo);
                        out.add(n - 8).cast::<u64>().write_unaligned(hi);
                        ((lo | hi) & 0x8080_8080_8080_8080) == 0
                    } else if n >= 4 {
                        let lo = p.cast::<u32>().read_unaligned();
                        let hi = p.add(n - 4).cast::<u32>().read_unaligned();
                        out.cast::<u32>().write_unaligned(lo);
                        out.add(n - 4).cast::<u32>().write_unaligned(hi);
                        ((lo | hi) & 0x8080_8080) == 0
                    } else if n >= 2 {
                        let lo = p.cast::<u16>().read_unaligned();
                        let hi = p.add(n - 2).cast::<u16>().read_unaligned();
                        out.cast::<u16>().write_unaligned(lo);
                        out.add(n - 2).cast::<u16>().write_unaligned(hi);
                        ((lo | hi) & 0x8080) == 0
                    } else {
                        let b = p.read();
                        out.write(b);
                        (b & 0x80) == 0
                    }
                };
                if is_ascii {
                    // SAFETY: `out` was allocated by `Vec::with_capacity(n)` with capacity `cap`,
                    // and its first `n` bytes were initialized above and verified ASCII (valid
                    // UTF-8).
                    unsafe { String::from_raw_parts(out, n, cap) }
                } else {
                    // SAFETY: `out` was allocated by `Vec::with_capacity(n)` with capacity `cap`,
                    // and its first `n` bytes were initialized above.
                    unsafe { finish_non_ascii_string(out, n, cap)? }
                }
            } else {
                // SAFETY: `rem_after_len >= n`, so `p..p + n` is readable within `cur.rest`.
                decode_long_string(unsafe { std::slice::from_raw_parts(p, n) })?
            };

            // SAFETY: `rem_after_len >= n`, so `p.add(n)` stays within `cur.rest`.
            p = unsafe { p.add(n) };
            // SAFETY: `guard.len < str_count <= strings.capacity()`, so `dst` points into
            // `strings`'s spare capacity, and incrementing `guard.len` immediately after writing
            // ensures `InitGuard::drop` commits every initialized `String` on return or unwind.
            unsafe {
                dst.write(s);
                guard.len += 1;
                dst = dst.add(1);
            }
        }
    }

    // SAFETY: `p` started at `cur.rest.as_ptr()` and advanced by `cur.rest.len() - rem`, so
    // `p..p + rem` is a valid suffix of `cur.rest`.
    cur.rest = unsafe { std::slice::from_raw_parts(p, rem) };
    Ok(strings)
}

#[cold]
#[inline(never)]
unsafe fn finish_non_ascii_string(
    ptr: *mut u8,
    len: usize,
    cap: usize,
) -> Result<String, DecodeErr> {
    // SAFETY: Caller allocated `ptr` via `Vec::with_capacity` with capacity `cap` and initialized
    // the first `len` bytes.
    let buf = unsafe { Vec::from_raw_parts(ptr, len, cap) };
    String::from_utf8(buf).map_err(|_| DecodeErr::InvalidUtf8)
}

#[cold]
#[inline(never)]
fn decode_long_string(slice: &[u8]) -> Result<String, DecodeErr> {
    let s = if slice.is_ascii() {
        // SAFETY: Every byte in `slice` is `< 0x80`, which is valid UTF-8.
        unsafe { std::str::from_utf8_unchecked(slice) }
    } else {
        std::str::from_utf8(slice).map_err(|_| DecodeErr::InvalidUtf8)?
    };
    Ok(s.to_owned())
}

#[inline(always)]
unsafe fn encode_string_pool(mut dst: *mut u8, mut strings: &[String]) -> *mut u8 {
    while let Some((s, rest)) = strings.split_first() {
        let bytes = s.as_bytes();
        let n = bytes.len();
        if n > 16 {
            // SAFETY: Caller guarantees `dst` has space for all remaining strings in `strings`.
            return unsafe { encode_string_pool_long(dst, strings) };
        }
        // SAFETY: Caller guarantees `dst` has at least `4 + n` writable bytes for this string.
        unsafe {
            dst.cast::<u32>().write_unaligned((n as u32).to_le());
            dst = dst.add(4);
            let src = bytes.as_ptr();
            if n >= 8 {
                let lo = src.cast::<u64>().read_unaligned();
                let hi = src.add(n - 8).cast::<u64>().read_unaligned();
                dst.cast::<u64>().write_unaligned(lo);
                dst.add(n - 8).cast::<u64>().write_unaligned(hi);
            } else if n >= 4 {
                let lo = src.cast::<u32>().read_unaligned();
                let hi = src.add(n - 4).cast::<u32>().read_unaligned();
                dst.cast::<u32>().write_unaligned(lo);
                dst.add(n - 4).cast::<u32>().write_unaligned(hi);
            } else if n >= 2 {
                let lo = src.cast::<u16>().read_unaligned();
                let hi = src.add(n - 2).cast::<u16>().read_unaligned();
                dst.cast::<u16>().write_unaligned(lo);
                dst.add(n - 2).cast::<u16>().write_unaligned(hi);
            } else if n == 1 {
                dst.write(src.read());
            }
            dst = dst.add(n);
        }
        strings = rest;
    }
    dst
}

#[cold]
#[inline(never)]
unsafe fn encode_string_pool_long(mut dst: *mut u8, strings: &[String]) -> *mut u8 {
    for s in strings {
        let bytes = s.as_bytes();
        let n = bytes.len();
        // SAFETY: Caller guarantees `dst` has at least `4 + n` writable bytes for every string.
        unsafe {
            dst.cast::<u32>().write_unaligned((n as u32).to_le());
            dst = dst.add(4);
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, n);
            dst = dst.add(n);
        }
    }
    dst
}

type TemplateSitesAndDeps = (Vec<(Vec<u32>, Vec<u32>)>, Vec<ModuleDep>);

#[inline(never)]
fn decode_template_sites_and_deps<const VALIDATE: bool>(
    cur: &mut Reader<'_>,
    strings_len: usize,
) -> Result<TemplateSitesAndDeps, DecodeErr> {
    let site_count = cur.read_u32()? as usize;
    if cur.rest.len() / TEMPLATE_SITE_MIN_BYTES < site_count {
        return Err(DecodeErr::Eof);
    }
    let mut template_sites = Vec::with_capacity(site_count);
    let mut max_tpl_str: i64 = -1;
    for _ in 0..site_count {
        let cooked = decode_table::<4, _>(cur, |&b| {
            let idx = u32::from_le_bytes(b);
            if VALIDATE {
                max_tpl_str = max_tpl_str.max(idx as i64);
            }
            idx
        })?;
        let raw = decode_table::<4, _>(cur, |&b| {
            let idx = u32::from_le_bytes(b);
            if VALIDATE {
                max_tpl_str = max_tpl_str.max(idx as i64);
            }
            idx
        })?;
        template_sites.push((cooked, raw));
    }
    if VALIDATE && max_tpl_str >= strings_len as i64 {
        return Err(DecodeErr::Invalid("template string out of range"));
    }

    let mut max_dep_str: i64 = -1;
    let module_deps = decode_table::<MODULE_DEP_BYTES, _>(cur, |b| {
        let spec = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if VALIDATE {
            max_dep_str = max_dep_str.max(spec as i64);
        }
        ModuleDep {
            spec,
            is_json: b[4] & IMPORT_JSON_BIT != 0,
            is_defer: b[4] & IMPORT_DEFER_BIT != 0,
        }
    })?;
    if VALIDATE && max_dep_str >= strings_len as i64 {
        return Err(DecodeErr::Invalid("module dependency out of range"));
    }

    Ok((template_sites, module_deps))
}

#[inline(never)]
fn decode_module_record<const VALIDATE: bool>(
    cur: &mut Reader<'_>,
    strings_len: usize,
) -> Result<ModuleRecord, DecodeErr> {
    let word = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let mut ok = true;
    let imports = decode_table::<MODULE_IMPORT_BYTES, _>(cur, |b| {
        let request = word(b, 0);
        let import_name = word(b, 4);
        if VALIDATE {
            ok &=
                (request as usize) < strings_len && is_valid_import_name(import_name, strings_len);
        }
        ModuleImportEntry {
            request,
            import_name,
        }
    })?;
    let local_exports = decode_table::<MODULE_LOCAL_EXPORT_BYTES, _>(cur, |b| {
        let export_name = word(b, 0);
        let local_name = word(b, 4);
        if VALIDATE {
            ok &= (export_name as usize) < strings_len && (local_name as usize) < strings_len;
        }
        ModuleLocalExport {
            export_name,
            local_name,
        }
    })?;
    let indirect_exports = decode_table::<MODULE_INDIRECT_EXPORT_BYTES, _>(cur, |b| {
        let export_name = word(b, 0);
        let request = word(b, 4);
        let import_name = word(b, 8);
        if VALIDATE {
            ok &= (export_name as usize) < strings_len
                && (request as usize) < strings_len
                && is_valid_import_name(import_name, strings_len);
        }
        ModuleIndirectExport {
            export_name,
            request,
            import_name,
        }
    })?;
    let star_exports = decode_table::<MODULE_STAR_EXPORT_BYTES, _>(cur, |b| {
        let request = word(b, 0);
        if VALIDATE {
            ok &= (request as usize) < strings_len;
        }
        request
    })?;
    let flags = cur.read_u32()?;
    if VALIDATE && !ok {
        return Err(DecodeErr::Invalid("module record entry out of range"));
    }
    Ok(ModuleRecord {
        imports,
        local_exports,
        indirect_exports,
        star_exports,
        has_top_level_await: flags & MODULE_RECORD_TLA_BIT != 0,
    })
}

fn encode_function(w: &mut BufWriter<'_>, f: &FunctionProto) {
    let hdr0 = (f.name_str as u64)
        | ((f.arity as u64) << 32)
        | (u64::from(
            if f.has_rest { HAS_REST_BIT } else { 0 }
                | if f.strict { HAS_REST_STRICT_BIT } else { 0 }
                | if f.is_method { IS_METHOD_BIT } else { 0 }
                | if f.is_class_constructor {
                    IS_CLASS_CONSTRUCTOR_BIT
                } else {
                    0
                },
        ) << 48)
        | (u64::from(f.is_arrow) << 56);
    let hdr1 = u64::from(f.is_generator)
        | (u64::from(f.is_async) << 8)
        | (u64::from(f.uses_arguments) << 16)
        | (u64::from(f.mapped_arguments) << 17)
        | ((f.num_regs as u64) << 24)
        | ((f.num_local_cells as u64) << 40);
    w.write_u64_at(0, hdr0);
    w.write_u64_at(8, hdr1);

    if (f.captured_params.len() | f.upvalues.len() | f.handlers.len() | f.return_handlers.len())
        == 0
    {
        w.write_u64_at(15, (f.ic_count as u64) | ((f.length as u64) << 32));
        w.write_u64_at(23, 0);
        w.write_u64_at(29, 0);
        w.write_u64_at(33, (f.code.len() as u32 as u64) << 32);
        w.advance(FUNC_MIN_BYTES);
    } else {
        w.write_u64_at(15, (f.ic_count as u64) | ((f.length as u64) << 32));
        w.advance(FUNC_HEADER_BYTES);

        w.write_u32(f.captured_params.len() as u32);
        for &(param, cell) in &f.captured_params {
            w.write_u32_at(0, (param as u32) | ((cell as u32) << 16));
            w.advance(CAPTURED_PARAM_BYTES);
        }

        w.write_u32(f.upvalues.len() as u32);
        for &uv in &f.upvalues {
            w.write_u32_at(0, u32::from(uv.is_local) | ((uv.index as u32) << 8));
            w.advance(UPVALUE_BYTES);
        }

        w.write_u32(f.handlers.len() as u32);
        for &h in &f.handlers {
            w.write_u64_at(0, (h.try_start as u64) | ((h.try_end as u64) << 32));
            w.write_u64_at(8, (h.catch_pc as u64) | ((h.catch_reg as u64) << 32));
            w.advance(HANDLER_BYTES);
        }

        w.write_u32(f.return_handlers.len() as u32);
        for &rh in &f.return_handlers {
            w.write_u64_at(0, (rh.try_start as u64) | ((rh.try_end as u64) << 32));
            w.write_u64_at(8, (rh.handler_pc as u64) | ((rh.ret_reg as u64) << 32));
            w.advance(HANDLER_BYTES);
        }

        w.write_u32(f.code.len() as u32);
    }

    let mut dst = w.ptr;
    for instr in &f.code {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { w.end.offset_from(dst) } >= MAX_INSTR_BYTES as isize);
        // SAFETY: `max_encoded_len` reserves `MAX_INSTR_BYTES` per instruction plus
        // `BUF_SLACK_BYTES`, so at least `MAX_INSTR_BYTES` writable bytes remain at `dst`.
        dst = unsafe { encode_instr_at(dst, instr) };
    }
    w.ptr = dst;
    #[cfg(debug_assertions)]
    debug_assert!(unsafe { w.end.offset_from(w.ptr) } >= BUF_SLACK_BYTES as isize);
}

/// Decodes one `FunctionProto` from `cur` directly into `dst`.
///
/// On `Err` or unwind, `*dst` is left untouched (uninitialized) and any partially decoded child
/// tables are dropped before returning.
///
/// # Safety
/// `dst` must be valid for writes and properly aligned for `FunctionProto`.
unsafe fn decode_function_into<const VALIDATE: bool>(
    cur: &mut Reader<'_>,
    dst: *mut FunctionProto,
    fn_idx: u32,
    vctx: &mut DecodeValidateCtx<'_>,
) -> Result<(), DecodeErr> {
    let Some((prefix, after_prefix)) = cur.rest.split_first_chunk::<FUNC_MIN_BYTES>() else {
        return Err(DecodeErr::Eof);
    };

    let name_str = u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]);
    let num_regs = u16::from_le_bytes([prefix[11], prefix[12]]);
    let num_local_cells = u16::from_le_bytes([prefix[13], prefix[14]]);
    let ic_count = u32::from_le_bytes([prefix[15], prefix[16], prefix[17], prefix[18]]);

    if VALIDATE && (name_str as usize) >= vctx.strings_len {
        cold_path();
        return Err(DecodeErr::Invalid("function name out of range"));
    }

    // Fast path when all four metadata tables (`captured_params`, `upvalues`, `handlers`,
    // `return_handlers`) are empty: 16 zero bytes at `prefix[21..37]`, followed by `code_len`
    // at `prefix[37..41]`.
    // SAFETY: `prefix` has length `FUNC_MIN_BYTES == 41`, so `21..29` and `29..37` are in bounds.
    let tables_zero = unsafe {
        let base = prefix.as_ptr().add(FUNC_HEADER_BYTES);
        let lo = base.cast::<u64>().read_unaligned();
        let hi = base.add(8).cast::<u64>().read_unaligned();
        (lo | hi) == 0
    };
    if tables_zero {
        cur.rest = after_prefix;
        let code_len =
            u32::from_le_bytes([prefix[37], prefix[38], prefix[39], prefix[40]]) as usize;
        let (code, bounds) =
            decode_code_validated::<VALIDATE>(cur, code_len, fn_idx, vctx.deferred_protos)?;
        if VALIDATE {
            finish_function_code_validation(
                &code,
                &bounds,
                num_regs,
                num_local_cells,
                0,
                ic_count,
                vctx,
            )?;
        }
        // SAFETY: Caller guarantees `dst` is valid for writes and properly aligned.
        unsafe {
            write_function_proto(
                dst,
                prefix,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                code,
            );
        }
        return Ok(());
    }

    // SAFETY: `cur.rest.len() >= FUNC_MIN_BYTES > FUNC_HEADER_BYTES`.
    cur.rest = unsafe { cur.rest.get_unchecked(FUNC_HEADER_BYTES..) };
    let (captured_params, upvalues, handlers, return_handlers, code_len) =
        decode_function_tables_and_code_len::<VALIDATE>(cur, num_regs, num_local_cells)?;
    if VALIDATE && !upvalues.is_empty() {
        *vctx.any_upvalues = true;
    }
    let (code, bounds) =
        decode_code_validated::<VALIDATE>(cur, code_len, fn_idx, vctx.deferred_protos)?;
    if VALIDATE {
        finish_function_code_validation(
            &code,
            &bounds,
            num_regs,
            num_local_cells,
            upvalues.len(),
            ic_count,
            vctx,
        )?;
    }

    // SAFETY: Caller guarantees `dst` is valid for writes and properly aligned.
    unsafe {
        write_function_proto(
            dst,
            prefix,
            captured_params,
            upvalues,
            handlers,
            return_handlers,
            code,
        );
    }
    Ok(())
}

#[inline(always)]
fn finish_function_code_validation(
    code: &[Instr],
    bounds: &CodeBounds,
    num_regs: u16,
    num_local_cells: u16,
    num_upvalues: usize,
    ic_count: u32,
    vctx: &mut DecodeValidateCtx<'_>,
) -> Result<(), DecodeErr> {
    if !matches!(
        code.last(),
        Some(Instr::Return { .. } | Instr::Throw { .. } | Instr::Jump { .. })
    ) {
        cold_path();
        return Err(DecodeErr::Invalid(
            "function code does not end with a terminator",
        ));
    }
    if !bounds.check(
        num_regs,
        num_local_cells,
        num_upvalues,
        code.len(),
        ic_count,
        vctx.strings_len,
        vctx.constants_len,
        vctx.fn_count,
    ) {
        cold_path();
        return Err(DecodeErr::Invalid("instruction operand out of range"));
    }
    *vctx.max_template_site = (*vctx.max_template_site).max(bounds.max_site);
    Ok(())
}

#[cfg(test)]
fn decode_function(cur: &mut Reader<'_>) -> Result<FunctionProto, DecodeErr> {
    let mut slot = MaybeUninit::<FunctionProto>::uninit();
    let mut any_upvalues = false;
    let mut max_template_site = -1;
    let mut deferred_protos = DeferredProtos::new();
    let mut vctx = DecodeValidateCtx {
        strings_len: 0,
        constants_len: 0,
        fn_count: 0,
        any_upvalues: &mut any_upvalues,
        max_template_site: &mut max_template_site,
        deferred_protos: &mut deferred_protos,
    };
    // SAFETY: `slot` is properly aligned and valid for writes, and `decode_function_into`
    // initializes `*slot` whenever it returns `Ok(())`.
    unsafe {
        decode_function_into::<false>(cur, slot.as_mut_ptr(), 0, &mut vctx)?;
        Ok(slot.assume_init())
    }
}

#[inline(always)]
unsafe fn write_function_proto(
    dst: *mut FunctionProto,
    prefix: &[u8; FUNC_MIN_BYTES],
    captured_params: Vec<(u16, u16)>,
    upvalues: Vec<UpvalueDesc>,
    handlers: Vec<ExceptionHandler>,
    return_handlers: Vec<ReturnHandler>,
    code: Vec<Instr>,
) {
    // SAFETY: Caller guarantees `dst` is valid for writes and properly aligned.
    unsafe {
        dst.write(FunctionProto {
            source: SourceRange::default(),
            name_str: u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]),
            arity: u16::from_le_bytes([prefix[4], prefix[5]]),
            length: u16::from_le_bytes([prefix[19], prefix[20]]),
            has_rest: prefix[6] & HAS_REST_BIT != 0,
            is_arrow: prefix[7] != 0,
            is_generator: prefix[8] != 0,
            is_async: prefix[9] != 0,
            uses_arguments: prefix[10] & 1 != 0,
            mapped_arguments: prefix[10] & 2 != 0,
            strict: prefix[6] & HAS_REST_STRICT_BIT != 0,
            is_method: prefix[6] & IS_METHOD_BIT != 0,
            is_class_constructor: prefix[6] & IS_CLASS_CONSTRUCTOR_BIT != 0,
            num_regs: u16::from_le_bytes([prefix[11], prefix[12]]),
            num_local_cells: u16::from_le_bytes([prefix[13], prefix[14]]),
            captured_params,
            upvalues,
            ic_count: u32::from_le_bytes([prefix[15], prefix[16], prefix[17], prefix[18]]),
            handlers,
            return_handlers,
            code,
        });
    }
}

type FunctionTablesAndCodeLen = (
    Vec<(u16, u16)>,
    Vec<UpvalueDesc>,
    Vec<ExceptionHandler>,
    Vec<ReturnHandler>,
    usize,
);

#[inline(never)]
fn decode_function_tables_and_code_len<const VALIDATE: bool>(
    cur: &mut Reader<'_>,
    num_regs: u16,
    num_local_cells: u16,
) -> Result<FunctionTablesAndCodeLen, DecodeErr> {
    let mut max_param: i32 = -1;
    let mut max_cell: i32 = -1;
    let captured_params = decode_table::<CAPTURED_PARAM_BYTES, _>(cur, |b| {
        let param = u16::from_le_bytes([b[0], b[1]]);
        let cell = u16::from_le_bytes([b[2], b[3]]);
        if VALIDATE {
            max_param = max_param.max(param as i32);
            max_cell = max_cell.max(cell as i32);
        }
        (param, cell)
    })?;
    if VALIDATE && (max_param >= num_regs as i32 || max_cell >= num_local_cells as i32) {
        return Err(DecodeErr::Invalid("captured parameter out of range"));
    }

    let upvalues = decode_table::<UPVALUE_BYTES, _>(cur, |b| UpvalueDesc {
        is_local: b[0] != 0,
        index: u16::from_le_bytes([b[1], b[2]]),
    })?;

    let mut bad_handler_order = false;
    let mut max_try_end: i64 = -1;
    let mut max_handler_pc: i64 = -1;
    let mut max_handler_reg: i32 = -1;

    let handlers = decode_table::<HANDLER_BYTES, _>(cur, |b| {
        let try_start = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let try_end = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let catch_pc = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let catch_reg = u16::from_le_bytes([b[12], b[13]]);
        if VALIDATE {
            bad_handler_order |= try_start > try_end;
            max_try_end = max_try_end.max(try_end as i64);
            max_handler_pc = max_handler_pc.max(catch_pc as i64);
            max_handler_reg = max_handler_reg.max(catch_reg as i32);
        }
        ExceptionHandler {
            try_start,
            try_end,
            catch_pc,
            catch_reg,
        }
    })?;

    let return_handlers = decode_table::<HANDLER_BYTES, _>(cur, |b| {
        let try_start = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let try_end = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let handler_pc = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let ret_reg = u16::from_le_bytes([b[12], b[13]]);
        if VALIDATE {
            bad_handler_order |= try_start > try_end;
            max_try_end = max_try_end.max(try_end as i64);
            max_handler_pc = max_handler_pc.max(handler_pc as i64);
            max_handler_reg = max_handler_reg.max(ret_reg as i32);
        }
        ReturnHandler {
            try_start,
            try_end,
            handler_pc,
            ret_reg,
        }
    })?;

    let code_len = cur.read_u32()? as usize;
    if VALIDATE
        && (bad_handler_order
            || max_try_end > code_len as i64
            || max_handler_pc >= code_len as i64
            || max_handler_reg >= num_regs as i32)
    {
        return Err(DecodeErr::Invalid("exception handler out of range"));
    }

    Ok((
        captured_params,
        upvalues,
        handlers,
        return_handlers,
        code_len,
    ))
}

/// Number of dense wire opcodes (`0..OPCODE_COUNT`).
const OPCODE_COUNT: usize = 123;
/// Assigned wire opcodes above the dense range, in ascending order. Other opcodes from
/// `OPCODE_COUNT` to 255 are unassigned. To add an instruction here, add its opcode to this list,
/// to the dispatch macros, and its sample to `HIGH_SAMPLES` in the layout checks.
const HIGH_OPCODES: [u8; 19] = [
    180, 181, // Global declarations and `delete` of global bindings.
    182, // Initialization of global lexical bindings.
    190, 191, // Temporal dead zone checks.
    192, 193, 194, 195, // Super property references.
    200, // Property key conversion before evaluating an assigned value.
    210, // Source phase `import()`.
    211, // Defer phase `import()`.
    220, // `super()` in an arrow function.
    230, // `for-in` key checks.
    231, 232, 233, // Decorator contexts and initializers.
    240, // RegExp literal with an exact UTF-16 pattern.
    250, // `new` with spread arguments.
];

/// Whether `op` is in [`HIGH_OPCODES`].
const fn is_high_opcode(op: usize) -> bool {
    let mut i = 0;
    while i < HIGH_OPCODES.len() {
        if HIGH_OPCODES[i] as usize == op {
            return true;
        }
        i += 1;
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum InstrShape {
    Invalid = 0,
    Empty = 1,
    U16 = 2,
    U32 = 3,
    U16x2 = 4,
    U16x3 = 5,
    U16U32 = 6,
    U32U16 = 7,
    U16x2U32 = 8,
    U16x4 = 9,
    U16U32U16 = 10,
    U16U32U16x2 = 11,
    GetProp = 12,
    SetProp = 13,
    CallMethod = 14,
    Rare = 15,
}

/// Dispatches an `.sjec` wire opcode (`u8`) to a handler per payload shape.
///
/// Explicit integer literals (rather than `a..=b` range patterns) ensure rustc lowers the
/// entire `0..=121` and [`HIGH_OPCODES`] dispatch into a single dense jump table pointing directly at
/// the 15 compact shape blocks, without peeling ranges into a multi-branch fallback chain.
macro_rules! dispatch_op_shape {
    (
        $op:expr,
        empty => $empty:expr,
        u16 => $u16:expr,
        u32 => $u32:expr,
        u16x2 => $u16x2:expr,
        u16x3 => $u16x3:expr,
        u16_u32 => $u16_u32:expr,
        u32_u16 => $u32_u16:expr,
        u16x2_u32 => $u16x2_u32:expr,
        u16x4 => $u16x4:expr,
        u16_u32_u16 => $u16_u32_u16:expr,
        u16_u32_u16x2 => $u16_u32_u16x2:expr,
        get_prop => $get_prop:expr,
        set_prop => $set_prop:expr,
        call_method => $call_method:expr,
        rare => $rare:expr,
        invalid => $invalid:expr $(,)?
    ) => {
        #[allow(clippy::manual_range_patterns)]
        match $op {
            73 | 120 => $empty,
            2 | 3 | 4 | 5 | 6 | 30 | 31 | 71 | 72 | 77 | 78 | 79 | 80 | 91 | 100 | 106 | 108
            | 113 | 190 | 192 | 233 => $u16,
            45 | 96 | 180 | 195 => $u32,
            7 | 10 | 11 | 12 | 13 | 22 | 23 | 32 | 33 | 34 | 53 | 55 | 56 | 57 | 63 | 64 | 75
            | 81 | 82 | 83 | 86 | 101 | 102 | 112 | 121 | 200 => $u16x2,
            14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 24 | 25 | 26 | 27 | 28 | 29 | 35 | 36 | 37
            | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 54 | 60 | 61 | 62 | 84 | 99 | 105 | 111 | 115
            | 116 | 118 | 193 | 210 | 211 | 250 => $u16x3,
            0 | 1 | 8 | 46 | 47 | 48 | 49 | 65 | 76 | 85 | 114 | 181 | 191 => $u16_u32,
            9 | 107 | 182 => $u32_u16,
            50 | 51 | 52 | 92 => $u16x2_u32,
            66 | 69 | 70 | 117 | 194 | 220 | 230 | 231 | 232 => $u16x4,
            93 | 110 => $u16_u32_u16,
            68 | 94 => $u16_u32_u16x2,
            58 => $get_prop,
            59 => $set_prop,
            67 => $call_method,
            74 | 87 | 88 | 89 | 90 | 95 | 97 | 98 | 103 | 104 | 109 | 119 | 122 | 240 => $rare,
            _ => $invalid,
        }
    };
}

/// Dispatches an `.sjec` wire opcode (`u8`) to a fused decode-and-validate handler.
///
/// Groups all assigned opcodes by `(wire_shape, validation_kind)` using explicit integer literals
/// so rustc lowers the dispatch into a single dense 256-entry jump table while keeping each arm's
/// byte length a compile-time constant and validating operands straight from the decoded registers.
macro_rules! dispatch_op_decode_validate {
    (
        $op:expr,
        empty => $empty:expr,
        u16_reg => $u16_reg:expr,
        u16_cell => $u16_cell:expr,
        u32_pc => $u32_pc:expr,
        u32_str => $u32_str:expr,
        u16x2_reg2 => $u16x2_reg2:expr,
        u16x2_reg1 => $u16x2_reg1:expr,
        u16x2_reg_upval => $u16x2_reg_upval:expr,
        u16x2_upval_reg => $u16x2_upval_reg:expr,
        u16x2_reg_cell => $u16x2_reg_cell:expr,
        u16x2_cell_reg => $u16x2_cell_reg:expr,
        u16x3_reg3 => $u16x3_reg3:expr,
        u16x3_reg2 => $u16x3_reg2:expr,
        u16x3_reg_regs => $u16x3_reg_regs:expr,
        u16x3_reg_args => $u16x3_reg_args:expr,
        u16x3_reg2_optreg => $u16x3_reg2_optreg:expr,
        u32_u16_str_reg => $u32_u16_str_reg:expr,
        u16_u32_reg_const => $u16_u32_reg_const:expr,
        u16_u32_reg1 => $u16_u32_reg1:expr,
        u16_u32_reg_str => $u16_u32_reg_str:expr,
        u16_u32_reg_pc => $u16_u32_reg_pc:expr,
        u16_u32_reg_proto => $u16_u32_reg_proto:expr,
        u16_u32_reg_site => $u16_u32_reg_site:expr,
        u16x2_u32_reg2_pc => $u16x2_u32_reg2_pc:expr,
        u16x2_u32_reg1_imm_pc => $u16x2_u32_reg1_imm_pc:expr,
        u16x2_u32_reg2_str => $u16x2_u32_reg2_str:expr,
        u16x4_reg2_args => $u16x4_reg2_args:expr,
        u16x4_reg4 => $u16x4_reg4:expr,
        u16x4_reg3 => $u16x4_reg3:expr,
        u16x4_super_call_from => $u16x4_super_call_from:expr,
        u16_u32_u16_reg_str_reg => $u16_u32_u16_reg_str_reg:expr,
        u16_u32_u16x2_call_known => $u16_u32_u16x2_call_known:expr,
        u16_u32_u16x2_resolve_with => $u16_u32_u16x2_resolve_with:expr,
        get_prop => $get_prop:expr,
        set_prop => $set_prop:expr,
        call_method => $call_method:expr,
        rare => $rare:expr,
        invalid => $invalid:expr $(,)?
    ) => {{
        #[allow(clippy::manual_range_patterns)]
        match $op {
            73 | 120 => $empty,
            2 | 3 | 4 | 5 | 6 | 30 | 31 | 71 | 72 | 78 | 79 | 80 | 91 | 100 | 106 | 108 | 113
            | 190 | 192 | 233 => $u16_reg,
            77 => $u16_cell,
            45 => $u32_pc,
            96 | 180 | 195 => $u32_str,
            7 | 22 | 23 | 32 | 33 | 34 | 55 | 56 | 57 | 63 | 64 | 75 | 81 | 82 | 83 | 86 | 101
            | 102 | 112 | 121 | 200 => $u16x2_reg2,
            53 => $u16x2_reg1,
            10 => $u16x2_reg_upval,
            11 => $u16x2_upval_reg,
            12 => $u16x2_reg_cell,
            13 => $u16x2_cell_reg,
            14 | 16 | 18 | 19 | 20 | 21 | 24 | 25 | 26 | 27 | 28 | 29 | 35 | 36 | 37 | 38 | 39
            | 40 | 41 | 42 | 43 | 44 | 60 | 61 | 62 | 99 | 111 | 115 | 118 | 193 | 250 => {
                $u16x3_reg3
            }
            15 | 17 | 116 => $u16x3_reg2,
            54 => $u16x3_reg_regs,
            84 => $u16x3_reg_args,
            105 | 210 | 211 => $u16x3_reg2_optreg,
            9 | 107 | 182 => $u32_u16_str_reg,
            0 => $u16_u32_reg_const,
            1 => $u16_u32_reg1,
            8 | 76 | 85 | 181 | 191 => $u16_u32_reg_str,
            46 | 47 | 48 | 49 => $u16_u32_reg_pc,
            65 => $u16_u32_reg_proto,
            114 => $u16_u32_reg_site,
            50 | 51 => $u16x2_u32_reg2_pc,
            52 => $u16x2_u32_reg1_imm_pc,
            92 => $u16x2_u32_reg2_str,
            66 | 70 => $u16x4_reg2_args,
            69 | 230 => $u16x4_reg4,
            117 | 194 | 231 | 232 => $u16x4_reg3,
            220 => $u16x4_super_call_from,
            93 | 110 => $u16_u32_u16_reg_str_reg,
            68 => $u16_u32_u16x2_call_known,
            94 => $u16_u32_u16x2_resolve_with,
            58 => $get_prop,
            59 => $set_prop,
            67 => $call_method,
            74 | 87 | 88 | 89 | 90 | 95 | 97 | 98 | 103 | 104 | 109 | 119 | 122 | 240 => $rare,
            _ => $invalid,
        }
    }};
}

/// Dispatches an `.sjec` wire opcode (`u8`) to a little-endian decode shape handler.
///
/// Merges shapes with identical little-endian wire-to-memory copies and constant lengths
/// (`u32` + `u16x2` -> 5 bytes, `u16x3` + `u32_u16` -> 7 bytes, `u16x2_u32` + `u16x4` -> 9 bytes),
/// reducing the dense jump table from 15 to 12 targets while preserving compile-time constant
/// lengths in every arm.
#[cfg(target_endian = "little")]
macro_rules! dispatch_le_decode_shape {
    (
        $op:expr,
        empty => $empty:expr,
        u16 => $u16:expr,
        payload4 => $payload4:expr,
        payload6 => $payload6:expr,
        u16_u32 => $u16_u32:expr,
        payload8 => $payload8:expr,
        u16_u32_u16 => $u16_u32_u16:expr,
        u16_u32_u16x2 => $u16_u32_u16x2:expr,
        get_prop => $get_prop:expr,
        set_prop => $set_prop:expr,
        call_method => $call_method:expr,
        rare => $rare:expr,
        invalid => $invalid:expr $(,)?
    ) => {{
        #[allow(clippy::manual_range_patterns)]
        match $op {
            73 | 120 => $empty,
            2 | 3 | 4 | 5 | 6 | 30 | 31 | 71 | 72 | 77 | 78 | 79 | 80 | 91 | 100 | 106 | 108
            | 113 | 190 | 192 | 233 => $u16,
            7 | 10 | 11 | 12 | 13 | 22 | 23 | 32 | 33 | 34 | 45 | 53 | 55 | 56 | 57 | 63 | 64
            | 75 | 81 | 82 | 83 | 86 | 96 | 101 | 102 | 112 | 121 | 180 | 195 | 200 => $payload4,
            9 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 24 | 25 | 26 | 27 | 28 | 29 | 35 | 36
            | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 54 | 60 | 61 | 62 | 84 | 99 | 105 | 107
            | 111 | 115 | 116 | 118 | 182 | 193 | 210 | 211 | 250 => $payload6,
            0 | 1 | 8 | 46 | 47 | 48 | 49 | 65 | 76 | 85 | 114 | 181 | 191 => $u16_u32,
            50 | 51 | 52 | 66 | 69 | 70 | 92 | 117 | 194 | 220 | 230 | 231 | 232 => $payload8,
            93 | 110 => $u16_u32_u16,
            68 | 94 => $u16_u32_u16x2,
            58 => $get_prop,
            59 => $set_prop,
            67 => $call_method,
            74 | 87 | 88 | 89 | 90 | 95 | 97 | 98 | 103 | 104 | 109 | 119 | 122 | 240 => $rare,
            _ => $invalid,
        }
    }};
}

const fn shape_of_op(op: u8) -> InstrShape {
    dispatch_op_shape!(
        op,
        empty => InstrShape::Empty,
        u16 => InstrShape::U16,
        u32 => InstrShape::U32,
        u16x2 => InstrShape::U16x2,
        u16x3 => InstrShape::U16x3,
        u16_u32 => InstrShape::U16U32,
        u32_u16 => InstrShape::U32U16,
        u16x2_u32 => InstrShape::U16x2U32,
        u16x4 => InstrShape::U16x4,
        u16_u32_u16 => InstrShape::U16U32U16,
        u16_u32_u16x2 => InstrShape::U16U32U16x2,
        get_prop => InstrShape::GetProp,
        set_prop => InstrShape::SetProp,
        call_method => InstrShape::CallMethod,
        rare => InstrShape::Rare,
        invalid => InstrShape::Invalid,
    )
}

#[cfg(target_endian = "little")]
const ENCODE_GROUP_B_FLAG: u8 = 0x80;
#[cfg(target_endian = "little")]
const ENCODE_SET_PROP_FLAG: u8 = 0x40;
#[cfg(target_endian = "little")]
const ENCODE_LEN_MASK: u8 = 0x3f;

/// Per-opcode encode metadata for little-endian targets:
/// - `0`: rare or invalid opcode (dispatched to cold `encode_rare_instr`)
/// - `len` (`1..=17`): Group A (contiguous payload at `Instr[4..]` matching wire `dst[1..]`)
/// - `0x80 | len` (`len` in `{7, 9, 11}`): Group B (non-`SetProp`: `u16` at `Instr[4..6]`,
///   2-byte enum padding at `Instr[6..8]`, remaining fields starting at `Instr[8..]`)
/// - `0xC0 | 13`: `SetProp` (Group B plus trailing `ic` at `Instr[16..20] -> dst[9..13]`)
#[cfg(target_endian = "little")]
const ENCODE_META: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut op = 0usize;
    while op < 256 {
        table[op] = match shape_of_op(op as u8) {
            InstrShape::Empty => 1,
            InstrShape::U16 => 3,
            InstrShape::U32 | InstrShape::U16x2 => 5,
            InstrShape::U16x3 | InstrShape::U32U16 => 7,
            InstrShape::U16x2U32 | InstrShape::U16x4 => 9,
            InstrShape::GetProp => 13,
            InstrShape::CallMethod => 17,
            InstrShape::U16U32 => ENCODE_GROUP_B_FLAG | 7,
            InstrShape::U16U32U16 => ENCODE_GROUP_B_FLAG | 9,
            InstrShape::U16U32U16x2 => ENCODE_GROUP_B_FLAG | 11,
            InstrShape::SetProp => ENCODE_GROUP_B_FLAG | ENCODE_SET_PROP_FLAG | 13,
            InstrShape::Rare | InstrShape::Invalid => 0,
        };
        op += 1;
    }
    table
};

// Compile-time RFC-2195 layout verification for `#[repr(C, u8)] Instr`.
// Every variant's discriminant and every payload field's byte offset and size are checked
// against `dispatch_op_shape!`, and an exhaustive match ensures any new variant causes a
// compile error until registered in the shape dispatch.
const _: () = {
    assert!(std::mem::size_of::<Instr>() == 20);
    assert!(std::mem::align_of::<Instr>() == 4);
    assert!(std::mem::size_of::<MaybeUninit<Instr>>() == 20);
    assert!(std::mem::align_of::<MaybeUninit<Instr>>() == 4);
    assert!(FAST_TAIL_MARGIN == 11);
    assert!(FAST_TAIL_MARGIN <= MAX_INSTR_BYTES);
    assert!(1 + BUF_SLACK_BYTES >= MAX_INSTR_BYTES);

    let mut op = 0usize;
    while op < 256 {
        let assigned = op < OPCODE_COUNT || is_high_opcode(op);
        assert!((shape_of_op(op as u8) as u8 != InstrShape::Invalid as u8) == assigned);
        let validated_shape = dispatch_op_decode_validate!(
            op as u8,
            empty => InstrShape::Empty,
            u16_reg => InstrShape::U16,
            u16_cell => InstrShape::U16,
            u32_pc => InstrShape::U32,
            u32_str => InstrShape::U32,
            u16x2_reg2 => InstrShape::U16x2,
            u16x2_reg1 => InstrShape::U16x2,
            u16x2_reg_upval => InstrShape::U16x2,
            u16x2_upval_reg => InstrShape::U16x2,
            u16x2_reg_cell => InstrShape::U16x2,
            u16x2_cell_reg => InstrShape::U16x2,
            u16x3_reg3 => InstrShape::U16x3,
            u16x3_reg2 => InstrShape::U16x3,
            u16x3_reg_regs => InstrShape::U16x3,
            u16x3_reg_args => InstrShape::U16x3,
            u16x3_reg2_optreg => InstrShape::U16x3,
            u32_u16_str_reg => InstrShape::U32U16,
            u16_u32_reg_const => InstrShape::U16U32,
            u16_u32_reg1 => InstrShape::U16U32,
            u16_u32_reg_str => InstrShape::U16U32,
            u16_u32_reg_pc => InstrShape::U16U32,
            u16_u32_reg_proto => InstrShape::U16U32,
            u16_u32_reg_site => InstrShape::U16U32,
            u16x2_u32_reg2_pc => InstrShape::U16x2U32,
            u16x2_u32_reg1_imm_pc => InstrShape::U16x2U32,
            u16x2_u32_reg2_str => InstrShape::U16x2U32,
            u16x4_reg2_args => InstrShape::U16x4,
            u16x4_reg4 => InstrShape::U16x4,
            u16x4_reg3 => InstrShape::U16x4,
            u16x4_super_call_from => InstrShape::U16x4,
            u16_u32_u16_reg_str_reg => InstrShape::U16U32U16,
            u16_u32_u16x2_call_known => InstrShape::U16U32U16x2,
            u16_u32_u16x2_resolve_with => InstrShape::U16U32U16x2,
            get_prop => InstrShape::GetProp,
            set_prop => InstrShape::SetProp,
            call_method => InstrShape::CallMethod,
            rare => InstrShape::Rare,
            invalid => InstrShape::Invalid,
        );
        assert!(validated_shape as u8 == shape_of_op(op as u8) as u8);
        op += 1;
    }

    #[cfg(target_endian = "little")]
    {
        let mut op = 0usize;
        while op < 256 {
            let expected = match shape_of_op(op as u8) {
                InstrShape::Empty => 1,
                InstrShape::U16 => 3,
                InstrShape::U32 | InstrShape::U16x2 => 5,
                InstrShape::U16x3 | InstrShape::U32U16 => 7,
                InstrShape::U16x2U32 | InstrShape::U16x4 => 9,
                InstrShape::GetProp => 13,
                InstrShape::CallMethod => 17,
                InstrShape::U16U32 => ENCODE_GROUP_B_FLAG | 7,
                InstrShape::U16U32U16 => ENCODE_GROUP_B_FLAG | 9,
                InstrShape::U16U32U16x2 => ENCODE_GROUP_B_FLAG | 11,
                InstrShape::SetProp => ENCODE_GROUP_B_FLAG | ENCODE_SET_PROP_FLAG | 13,
                InstrShape::Rare | InstrShape::Invalid => 0,
            };
            assert!(ENCODE_META[op] == expected);
            if expected != 0 {
                let len = (expected & ENCODE_LEN_MASK) as usize;
                assert!(len >= 1 && len <= MAX_INSTR_BYTES);
            }

            let le_shape: u8 = dispatch_le_decode_shape!(
                op as u8,
                empty => 1,
                u16 => 2,
                payload4 => 3,
                payload6 => 4,
                u16_u32 => 5,
                payload8 => 6,
                u16_u32_u16 => 7,
                u16_u32_u16x2 => 8,
                get_prop => 9,
                set_prop => 10,
                call_method => 11,
                rare => 12,
                invalid => 0,
            );
            let expected_le_shape: u8 = match shape_of_op(op as u8) {
                InstrShape::Invalid => 0,
                InstrShape::Empty => 1,
                InstrShape::U16 => 2,
                InstrShape::U32 | InstrShape::U16x2 => 3,
                InstrShape::U16x3 | InstrShape::U32U16 => 4,
                InstrShape::U16U32 => 5,
                InstrShape::U16x2U32 | InstrShape::U16x4 => 6,
                InstrShape::U16U32U16 => 7,
                InstrShape::U16U32U16x2 => 8,
                InstrShape::GetProp => 9,
                InstrShape::SetProp => 10,
                InstrShape::CallMethod => 11,
                InstrShape::Rare => 12,
            };
            assert!(le_shape == expected_le_shape);

            op += 1;
        }
    }

    const fn tag_of(instr: &Instr) -> u8 {
        // SAFETY: `Instr` is `#[repr(C, u8)]`, so byte 0 is always the initialized `u8` tag.
        unsafe { *(instr as *const Instr).cast::<u8>() }
    }

    const fn field_off<T>(base: &Instr, field: &T) -> usize {
        // SAFETY: `field` borrows a field inside `base`, so both pointers lie in one allocation.
        unsafe {
            (field as *const T)
                .cast::<u8>()
                .offset_from((base as *const Instr).cast::<u8>()) as usize
        }
    }

    const fn check_empty(instr: Instr, op: u8) {
        assert!(tag_of(&instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::Empty as u8);
    }

    const fn check_u16<A>(instr: &Instr, op: u8, a: &A) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U16 as u8);
        assert!(std::mem::size_of::<A>() == 2 && field_off(instr, a) == 4);
    }

    const fn check_u32<A>(instr: &Instr, op: u8, a: &A) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U32 as u8);
        assert!(std::mem::size_of::<A>() == 4 && field_off(instr, a) == 4);
    }

    const fn check_u16x2<A, B>(instr: &Instr, op: u8, a: &A, b: &B) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U16x2 as u8);
        assert!(std::mem::size_of::<A>() == 2 && field_off(instr, a) == 4);
        assert!(std::mem::size_of::<B>() == 2 && field_off(instr, b) == 6);
    }

    const fn check_u16x3<A, B, C>(instr: &Instr, op: u8, a: &A, b: &B, c: &C) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U16x3 as u8);
        assert!(std::mem::size_of::<A>() == 2 && field_off(instr, a) == 4);
        assert!(std::mem::size_of::<B>() == 2 && field_off(instr, b) == 6);
        assert!(std::mem::size_of::<C>() == 2 && field_off(instr, c) == 8);
    }

    const fn check_u16_u32<A, B>(instr: &Instr, op: u8, a: &A, b: &B) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U16U32 as u8);
        assert!(std::mem::size_of::<A>() == 2 && field_off(instr, a) == 4);
        assert!(std::mem::size_of::<B>() == 4 && field_off(instr, b) == 8);
    }

    const fn check_u32_u16<A, B>(instr: &Instr, op: u8, a: &A, b: &B) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U32U16 as u8);
        assert!(std::mem::size_of::<A>() == 4 && field_off(instr, a) == 4);
        assert!(std::mem::size_of::<B>() == 2 && field_off(instr, b) == 8);
    }

    const fn check_u16x2_u32<A, B, C>(instr: &Instr, op: u8, a: &A, b: &B, c: &C) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U16x2U32 as u8);
        assert!(std::mem::size_of::<A>() == 2 && field_off(instr, a) == 4);
        assert!(std::mem::size_of::<B>() == 2 && field_off(instr, b) == 6);
        assert!(std::mem::size_of::<C>() == 4 && field_off(instr, c) == 8);
    }

    const fn check_u16x4<A, B, C, D>(instr: &Instr, op: u8, a: &A, b: &B, c: &C, d: &D) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U16x4 as u8);
        assert!(std::mem::size_of::<A>() == 2 && field_off(instr, a) == 4);
        assert!(std::mem::size_of::<B>() == 2 && field_off(instr, b) == 6);
        assert!(std::mem::size_of::<C>() == 2 && field_off(instr, c) == 8);
        assert!(std::mem::size_of::<D>() == 2 && field_off(instr, d) == 10);
    }

    const fn check_u16_u32_u16<A, B, C>(instr: &Instr, op: u8, a: &A, b: &B, c: &C) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U16U32U16 as u8);
        assert!(std::mem::size_of::<A>() == 2 && field_off(instr, a) == 4);
        assert!(std::mem::size_of::<B>() == 4 && field_off(instr, b) == 8);
        assert!(std::mem::size_of::<C>() == 2 && field_off(instr, c) == 12);
    }

    const fn check_u16_u32_u16x2<A, B, C, D>(instr: &Instr, op: u8, a: &A, b: &B, c: &C, d: &D) {
        assert!(tag_of(instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::U16U32U16x2 as u8);
        assert!(std::mem::size_of::<A>() == 2 && field_off(instr, a) == 4);
        assert!(std::mem::size_of::<B>() == 4 && field_off(instr, b) == 8);
        assert!(std::mem::size_of::<C>() == 2 && field_off(instr, c) == 12);
        assert!(std::mem::size_of::<D>() == 2 && field_off(instr, d) == 14);
    }

    const fn check_rare(instr: Instr, op: u8) {
        assert!(tag_of(&instr) == op);
        assert!(shape_of_op(op) as u8 == InstrShape::Rare as u8);
    }

    const fn verify_variant(instr: Instr) {
        match &instr {
            Instr::LoadConst { dst, idx } => check_u16_u32(&instr, 0, dst, idx),
            Instr::LoadInt { dst, imm } => check_u16_u32(&instr, 1, dst, imm),
            Instr::LoadUndef { dst } => check_u16(&instr, 2, dst),
            Instr::LoadNull { dst } => check_u16(&instr, 3, dst),
            Instr::LoadTrue { dst } => check_u16(&instr, 4, dst),
            Instr::LoadFalse { dst } => check_u16(&instr, 5, dst),
            Instr::LoadThis { dst } => check_u16(&instr, 6, dst),
            Instr::Move { dst, src } => check_u16x2(&instr, 7, dst, src),
            Instr::GetGlobal { dst, name } => check_u16_u32(&instr, 8, dst, name),
            Instr::SetGlobal { name, src } => check_u32_u16(&instr, 9, name, src),
            Instr::GetUpval { dst, idx } => check_u16x2(&instr, 10, dst, idx),
            Instr::SetUpval { idx, src } => check_u16x2(&instr, 11, idx, src),
            Instr::GetLocalCell { dst, slot } => check_u16x2(&instr, 12, dst, slot),
            Instr::SetLocalCell { slot, src } => check_u16x2(&instr, 13, slot, src),
            Instr::Add { dst, lhs, rhs } => check_u16x3(&instr, 14, dst, lhs, rhs),
            Instr::AddIntImm { dst, lhs, imm } => check_u16x3(&instr, 15, dst, lhs, imm),
            Instr::Sub { dst, lhs, rhs } => check_u16x3(&instr, 16, dst, lhs, rhs),
            Instr::SubIntImm { dst, lhs, imm } => check_u16x3(&instr, 17, dst, lhs, imm),
            Instr::Mul { dst, lhs, rhs } => check_u16x3(&instr, 18, dst, lhs, rhs),
            Instr::Div { dst, lhs, rhs } => check_u16x3(&instr, 19, dst, lhs, rhs),
            Instr::Rem { dst, lhs, rhs } => check_u16x3(&instr, 20, dst, lhs, rhs),
            Instr::Pow { dst, lhs, rhs } => check_u16x3(&instr, 21, dst, lhs, rhs),
            Instr::Neg { dst, src } => check_u16x2(&instr, 22, dst, src),
            Instr::BitNot { dst, src } => check_u16x2(&instr, 23, dst, src),
            Instr::BitAnd { dst, lhs, rhs } => check_u16x3(&instr, 24, dst, lhs, rhs),
            Instr::BitOr { dst, lhs, rhs } => check_u16x3(&instr, 25, dst, lhs, rhs),
            Instr::BitXor { dst, lhs, rhs } => check_u16x3(&instr, 26, dst, lhs, rhs),
            Instr::Shl { dst, lhs, rhs } => check_u16x3(&instr, 27, dst, lhs, rhs),
            Instr::Shr { dst, lhs, rhs } => check_u16x3(&instr, 28, dst, lhs, rhs),
            Instr::Ushr { dst, lhs, rhs } => check_u16x3(&instr, 29, dst, lhs, rhs),
            Instr::Inc { reg } => check_u16(&instr, 30, reg),
            Instr::Dec { reg } => check_u16(&instr, 31, reg),
            Instr::ToNumber { dst, src } => check_u16x2(&instr, 32, dst, src),
            Instr::ToNumeric { dst, src } => check_u16x2(&instr, 121, dst, src),
            Instr::GetSuperBase { dst } => check_u16(&instr, 192, dst),
            Instr::GetSuperRef { dst, base, key } => check_u16x3(&instr, 193, dst, base, key),
            Instr::SetSuperRef {
                base,
                key,
                val,
                strict,
            } => check_u16x4(&instr, 194, base, key, val, strict),
            Instr::SuperCallFrom {
                dst,
                func,
                args_start,
                argc,
            } => check_u16x4(&instr, 220, dst, func, args_start, argc),
            Instr::ThrowReferenceError { msg } => check_u32(&instr, 195, msg),
            Instr::Not { dst, src } => check_u16x2(&instr, 33, dst, src),
            Instr::TypeOf { dst, src } => check_u16x2(&instr, 34, dst, src),
            Instr::StrictEq { dst, lhs, rhs } => check_u16x3(&instr, 35, dst, lhs, rhs),
            Instr::StrictNe { dst, lhs, rhs } => check_u16x3(&instr, 36, dst, lhs, rhs),
            Instr::Eq { dst, lhs, rhs } => check_u16x3(&instr, 37, dst, lhs, rhs),
            Instr::Ne { dst, lhs, rhs } => check_u16x3(&instr, 38, dst, lhs, rhs),
            Instr::Lt { dst, lhs, rhs } => check_u16x3(&instr, 39, dst, lhs, rhs),
            Instr::Le { dst, lhs, rhs } => check_u16x3(&instr, 40, dst, lhs, rhs),
            Instr::Gt { dst, lhs, rhs } => check_u16x3(&instr, 41, dst, lhs, rhs),
            Instr::Ge { dst, lhs, rhs } => check_u16x3(&instr, 42, dst, lhs, rhs),
            Instr::In { dst, lhs, rhs } => check_u16x3(&instr, 43, dst, lhs, rhs),
            Instr::InstanceOf { dst, lhs, rhs } => check_u16x3(&instr, 44, dst, lhs, rhs),
            Instr::Jump { target } => check_u32(&instr, 45, target),
            Instr::JumpIfFalse { cond, target } => check_u16_u32(&instr, 46, cond, target),
            Instr::JumpIfTrue { cond, target } => check_u16_u32(&instr, 47, cond, target),
            Instr::JumpIfNullish { val, target } => check_u16_u32(&instr, 48, val, target),
            Instr::JumpIfNotNullish { val, target } => check_u16_u32(&instr, 49, val, target),
            Instr::LtJumpFalse { lhs, rhs, target } => {
                check_u16x2_u32(&instr, 50, lhs, rhs, target)
            }
            Instr::LeJumpFalse { lhs, rhs, target } => {
                check_u16x2_u32(&instr, 51, lhs, rhs, target)
            }
            Instr::LtIntImmJumpFalse { lhs, imm, target } => {
                check_u16x2_u32(&instr, 52, lhs, imm, target);
            }
            Instr::NewObject { dst, cap } => check_u16x2(&instr, 53, dst, cap),
            Instr::NewArray { dst, start, count } => check_u16x3(&instr, 54, dst, start, count),
            Instr::ArrayPush { arr, val } => check_u16x2(&instr, 55, arr, val),
            Instr::ArraySpread { arr, src } => check_u16x2(&instr, 56, arr, src),
            Instr::ObjectSpread { obj, src } => check_u16x2(&instr, 57, obj, src),
            Instr::GetProp { dst, obj, key, ic } => {
                assert!(tag_of(&instr) == 58);
                assert!(shape_of_op(58) as u8 == InstrShape::GetProp as u8);
                assert!(std::mem::size_of_val(dst) == 2 && field_off(&instr, dst) == 4);
                assert!(std::mem::size_of_val(obj) == 2 && field_off(&instr, obj) == 6);
                assert!(std::mem::size_of_val(key) == 4 && field_off(&instr, key) == 8);
                assert!(std::mem::size_of_val(ic) == 4 && field_off(&instr, ic) == 12);
            }
            Instr::SetProp { obj, key, val, ic } => {
                assert!(tag_of(&instr) == 59);
                assert!(shape_of_op(59) as u8 == InstrShape::SetProp as u8);
                assert!(std::mem::size_of_val(obj) == 2 && field_off(&instr, obj) == 4);
                assert!(std::mem::size_of_val(key) == 4 && field_off(&instr, key) == 8);
                assert!(std::mem::size_of_val(val) == 2 && field_off(&instr, val) == 12);
                assert!(std::mem::size_of_val(ic) == 4 && field_off(&instr, ic) == 16);
            }
            Instr::GetElem { dst, obj, key } => check_u16x3(&instr, 60, dst, obj, key),
            Instr::SetElem { obj, key, val } => check_u16x3(&instr, 61, obj, key, val),
            Instr::DeleteElem { dst, obj, key } => check_u16x3(&instr, 62, dst, obj, key),
            Instr::ObjectKeys { dst, obj } => check_u16x2(&instr, 63, dst, obj),
            Instr::ForInHas {
                state,
                obj,
                key,
                idx,
            } => check_u16x4(&instr, 230, state, obj, key, idx),
            Instr::SetProto { obj, proto } => check_u16x2(&instr, 64, obj, proto),
            Instr::MakeClosure { dst, proto_id } => check_u16_u32(&instr, 65, dst, proto_id),
            Instr::Call {
                dst,
                callee,
                args_start,
                argc,
            } => check_u16x4(&instr, 66, dst, callee, args_start, argc),
            Instr::CallMethod {
                dst,
                obj,
                key,
                args_start,
                argc,
                ic,
            } => {
                assert!(tag_of(&instr) == 67);
                assert!(shape_of_op(67) as u8 == InstrShape::CallMethod as u8);
                assert!(std::mem::size_of_val(dst) == 2 && field_off(&instr, dst) == 4);
                assert!(std::mem::size_of_val(obj) == 2 && field_off(&instr, obj) == 6);
                assert!(std::mem::size_of_val(key) == 4 && field_off(&instr, key) == 8);
                assert!(
                    std::mem::size_of_val(args_start) == 2 && field_off(&instr, args_start) == 12
                );
                assert!(std::mem::size_of_val(argc) == 2 && field_off(&instr, argc) == 14);
                assert!(std::mem::size_of_val(ic) == 4 && field_off(&instr, ic) == 16);
            }
            Instr::CallKnown {
                dst,
                proto_id,
                args_start,
                argc,
            } => check_u16_u32_u16x2(&instr, 68, dst, proto_id, args_start, argc),
            Instr::CallSpread {
                dst,
                callee,
                this_reg,
                args_arr,
            } => check_u16x4(&instr, 69, dst, callee, this_reg, args_arr),
            Instr::Construct {
                dst,
                callee,
                args_start,
                argc,
            } => check_u16x4(&instr, 70, dst, callee, args_start, argc),
            Instr::ConstructSpread {
                dst,
                callee,
                args_arr,
            } => check_u16x3(&instr, 250, dst, callee, args_arr),
            Instr::Return { val } => check_u16(&instr, 71, val),
            Instr::Throw { val } => check_u16(&instr, 72, val),
            Instr::Nop => check_empty(instr, 73),
            Instr::DefineAccessor { .. } => check_rare(instr, 74),
            Instr::ToString { dst, src } => check_u16x2(&instr, 75, dst, src),
            Instr::GetGlobalOrUndef { dst, name } => check_u16_u32(&instr, 76, dst, name),
            Instr::ReboxLocalCell { slot } => check_u16(&instr, 77, slot),
            Instr::LoadNewTarget { dst } => check_u16(&instr, 78, dst),
            Instr::LoadArguments { dst } => check_u16(&instr, 79, dst),
            Instr::FreezeObject { obj } => check_u16(&instr, 80, obj),
            Instr::SetHomeObject { func, home } => check_u16x2(&instr, 81, func, home),
            Instr::SetSuperCtor { func, super_ctor } => check_u16x2(&instr, 82, func, super_ctor),
            Instr::SetFieldInit { func, init_fn } => check_u16x2(&instr, 83, func, init_fn),
            Instr::SetFunctionName { func, key, prefix } => {
                check_u16x3(&instr, 116, func, key, prefix)
            }
            Instr::DefineMethod {
                obj,
                key,
                func,
                kind,
            } => check_u16x4(&instr, 117, obj, key, func, kind),
            Instr::SuperCall {
                dst,
                args_start,
                argc,
            } => check_u16x3(&instr, 84, dst, args_start, argc),
            Instr::GetSuperProp { dst, key } => check_u16_u32(&instr, 85, dst, key),
            Instr::GetSuperElem { dst, key } => check_u16x2(&instr, 86, dst, key),
            Instr::DefinePrivate { .. } => check_rare(instr, 87),
            Instr::GetPrivate { .. } => check_rare(instr, 88),
            Instr::SetPrivate { .. } => check_rare(instr, 89),
            Instr::HasPrivate { .. } => check_rare(instr, 90),
            Instr::EnterWith { obj } => check_u16(&instr, 91, obj),
            Instr::GetWithBinding { dst, obj, name } => check_u16x2_u32(&instr, 92, dst, obj, name),
            Instr::CoerceThis => check_empty(instr, 120),
            Instr::SetWithBinding { obj, name, src } => {
                check_u16_u32_u16(&instr, 93, obj, name, src)
            }
            Instr::ResolveWith {
                dst,
                name,
                objs,
                count,
            } => check_u16_u32_u16x2(&instr, 94, dst, name, objs, count),
            Instr::Dispose { .. } => check_rare(instr, 95),
            Instr::AddDisposable { .. } => check_rare(instr, 122),
            Instr::ThrowTypeError { msg } => check_u32(&instr, 96, msg),
            Instr::NewDecoratorContext {
                dst,
                name,
                inits,
                kind,
            } => check_u16x4(&instr, 231, dst, name, inits, kind),
            Instr::RunInitializers {
                list,
                this_reg,
                val,
                chain,
            } => check_u16x4(&instr, 232, list, this_reg, val, chain),
            Instr::CloseDecoratorContext { ctx } => check_u16(&instr, 233, ctx),
            Instr::DeclareGlobals { decls } => check_u32(&instr, 180, decls),
            Instr::DeleteGlobal { dst, name } => check_u16_u32(&instr, 181, dst, name),
            Instr::InitGlobal { name, src } => check_u32_u16(&instr, 182, name, src),
            Instr::LoadEmpty { dst } => check_u16(&instr, 190, dst),
            Instr::CheckTdz { src, name } => check_u16_u32(&instr, 191, src, name),
            Instr::CallWithThis { .. } => check_rare(instr, 97),
            Instr::DirectEval { .. } => check_rare(instr, 119),
            Instr::GetIterator { .. } => check_rare(instr, 98),
            Instr::IterStep {
                dst_val,
                dst_done,
                iter,
            } => check_u16x3(&instr, 99, dst_val, dst_done, iter),
            Instr::IterClose { iter } => check_u16(&instr, 100, iter),
            Instr::Yield { dst, val } => check_u16x2(&instr, 101, dst, val),
            Instr::Await { dst, val } => check_u16x2(&instr, 102, dst, val),
            Instr::NewRegExp { .. } => check_rare(instr, 103),
            Instr::NewRegExpUtf16 { .. } => check_rare(instr, 240),
            Instr::ImportModule { .. } => check_rare(instr, 104),
            Instr::DynamicImport { dst, spec, opts } => check_u16x3(&instr, 105, dst, spec, opts),
            Instr::DynamicImportSource { dst, spec, opts } => {
                check_u16x3(&instr, 210, dst, spec, opts)
            }
            Instr::DynamicImportDefer { dst, spec, opts } => {
                check_u16x3(&instr, 211, dst, spec, opts)
            }
            Instr::LoadImportMeta { dst } => check_u16(&instr, 106, dst),
            Instr::ExportBinding { name, val } => check_u32_u16(&instr, 107, name, val),
            Instr::ExportStar { ns } => check_u16(&instr, 108, ns),
            Instr::ReexportBinding { .. } => check_rare(instr, 109),
            Instr::DefineOwnProp { obj, key, val } => check_u16_u32_u16(&instr, 110, obj, key, val),
            Instr::DefineDataProp { obj, key, val } => check_u16x3(&instr, 111, obj, key, val),
            Instr::ObjectRest { dst, src, excluded } => {
                check_u16x3(&instr, 118, dst, src, excluded)
            }
            Instr::ToPropKey { dst, src } => check_u16x2(&instr, 112, dst, src),
            Instr::ToElemKey { obj, key } => check_u16x2(&instr, 200, obj, key),
            Instr::AllocPrivateBrand { dst } => check_u16(&instr, 113, dst),
            Instr::GetTemplateObject { dst, site_id } => check_u16_u32(&instr, 114, dst, site_id),
            Instr::MakeSuppressedError {
                dst,
                error,
                suppressed,
            } => check_u16x3(&instr, 115, dst, error, suppressed),
        }
    }

    const SAMPLES: [Instr; OPCODE_COUNT] = [
        Instr::LoadConst { dst: 0, idx: 0 },
        Instr::LoadInt { dst: 0, imm: 0 },
        Instr::LoadUndef { dst: 0 },
        Instr::LoadNull { dst: 0 },
        Instr::LoadTrue { dst: 0 },
        Instr::LoadFalse { dst: 0 },
        Instr::LoadThis { dst: 0 },
        Instr::Move { dst: 0, src: 0 },
        Instr::GetGlobal { dst: 0, name: 0 },
        Instr::SetGlobal { name: 0, src: 0 },
        Instr::GetUpval { dst: 0, idx: 0 },
        Instr::SetUpval { idx: 0, src: 0 },
        Instr::GetLocalCell { dst: 0, slot: 0 },
        Instr::SetLocalCell { slot: 0, src: 0 },
        Instr::Add {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::AddIntImm {
            dst: 0,
            lhs: 0,
            imm: 0,
        },
        Instr::Sub {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::SubIntImm {
            dst: 0,
            lhs: 0,
            imm: 0,
        },
        Instr::Mul {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Div {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Rem {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Pow {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Neg { dst: 0, src: 0 },
        Instr::BitNot { dst: 0, src: 0 },
        Instr::BitAnd {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::BitOr {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::BitXor {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Shl {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Shr {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Ushr {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Inc { reg: 0 },
        Instr::Dec { reg: 0 },
        Instr::ToNumber { dst: 0, src: 0 },
        Instr::Not { dst: 0, src: 0 },
        Instr::TypeOf { dst: 0, src: 0 },
        Instr::StrictEq {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::StrictNe {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Eq {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Ne {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Lt {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Le {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Gt {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Ge {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::In {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::InstanceOf {
            dst: 0,
            lhs: 0,
            rhs: 0,
        },
        Instr::Jump { target: 0 },
        Instr::JumpIfFalse { cond: 0, target: 0 },
        Instr::JumpIfTrue { cond: 0, target: 0 },
        Instr::JumpIfNullish { val: 0, target: 0 },
        Instr::JumpIfNotNullish { val: 0, target: 0 },
        Instr::LtJumpFalse {
            lhs: 0,
            rhs: 0,
            target: 0,
        },
        Instr::LeJumpFalse {
            lhs: 0,
            rhs: 0,
            target: 0,
        },
        Instr::LtIntImmJumpFalse {
            lhs: 0,
            imm: 0,
            target: 0,
        },
        Instr::NewObject { dst: 0, cap: 0 },
        Instr::NewArray {
            dst: 0,
            start: 0,
            count: 0,
        },
        Instr::ArrayPush { arr: 0, val: 0 },
        Instr::ArraySpread { arr: 0, src: 0 },
        Instr::ObjectSpread { obj: 0, src: 0 },
        Instr::GetProp {
            dst: 0,
            obj: 0,
            key: 0,
            ic: 0,
        },
        Instr::SetProp {
            obj: 0,
            key: 0,
            val: 0,
            ic: 0,
        },
        Instr::GetElem {
            dst: 0,
            obj: 0,
            key: 0,
        },
        Instr::SetElem {
            obj: 0,
            key: 0,
            val: 0,
        },
        Instr::DeleteElem {
            dst: 0,
            obj: 0,
            key: 0,
        },
        Instr::ObjectKeys { dst: 0, obj: 0 },
        Instr::SetProto { obj: 0, proto: 0 },
        Instr::MakeClosure {
            dst: 0,
            proto_id: 0,
        },
        Instr::Call {
            dst: 0,
            callee: 0,
            args_start: 0,
            argc: 0,
        },
        Instr::CallMethod {
            dst: 0,
            obj: 0,
            key: 0,
            args_start: 0,
            argc: 0,
            ic: 0,
        },
        Instr::CallKnown {
            dst: 0,
            proto_id: 0,
            args_start: 0,
            argc: 0,
        },
        Instr::CallSpread {
            dst: 0,
            callee: 0,
            this_reg: 0,
            args_arr: 0,
        },
        Instr::Construct {
            dst: 0,
            callee: 0,
            args_start: 0,
            argc: 0,
        },
        Instr::Return { val: 0 },
        Instr::Throw { val: 0 },
        Instr::Nop,
        Instr::DefineAccessor {
            obj: 0,
            key: 0,
            func: 0,
            is_setter: false,
        },
        Instr::ToString { dst: 0, src: 0 },
        Instr::GetGlobalOrUndef { dst: 0, name: 0 },
        Instr::ReboxLocalCell { slot: 0 },
        Instr::LoadNewTarget { dst: 0 },
        Instr::LoadArguments { dst: 0 },
        Instr::FreezeObject { obj: 0 },
        Instr::SetHomeObject { func: 0, home: 0 },
        Instr::SetSuperCtor {
            func: 0,
            super_ctor: 0,
        },
        Instr::SetFieldInit {
            func: 0,
            init_fn: 0,
        },
        Instr::SuperCall {
            dst: 0,
            args_start: 0,
            argc: 0,
        },
        Instr::GetSuperProp { dst: 0, key: 0 },
        Instr::GetSuperElem { dst: 0, key: 0 },
        Instr::DefinePrivate {
            obj: 0,
            brand: 0,
            slot_id: 0,
            val: 0,
            kind: 0,
        },
        Instr::GetPrivate {
            dst: 0,
            obj: 0,
            brand: 0,
            slot_id: 0,
        },
        Instr::SetPrivate {
            obj: 0,
            brand: 0,
            slot_id: 0,
            val: 0,
        },
        Instr::HasPrivate {
            dst: 0,
            obj: 0,
            brand: 0,
            slot_id: 0,
        },
        Instr::EnterWith { obj: 0 },
        Instr::GetWithBinding {
            dst: 0,
            obj: 0,
            name: 0,
        },
        Instr::SetWithBinding {
            obj: 0,
            name: 0,
            src: 0,
        },
        Instr::ResolveWith {
            dst: 0,
            name: 0,
            objs: 0,
            count: 0,
        },
        Instr::Dispose {
            reg: 0,
            is_async: false,
        },
        Instr::ThrowTypeError { msg: 0 },
        Instr::CallWithThis {
            dst: 0,
            callee: 0,
            this_reg: 0,
            args_start: 0,
            argc: 0,
        },
        Instr::GetIterator {
            dst: 0,
            src: 0,
            is_async: false,
        },
        Instr::IterStep {
            dst_val: 0,
            dst_done: 0,
            iter: 0,
        },
        Instr::IterClose { iter: 0 },
        Instr::Yield { dst: 0, val: 0 },
        Instr::Await { dst: 0, val: 0 },
        Instr::NewRegExp {
            dst: 0,
            pattern: 0,
            flags: 0,
        },
        Instr::ImportModule {
            dst: 0,
            spec: 0,
            is_json: false,
            is_defer: false,
        },
        Instr::DynamicImport {
            dst: 0,
            spec: 0,
            opts: 0,
        },
        Instr::LoadImportMeta { dst: 0 },
        Instr::ExportBinding { name: 0, val: 0 },
        Instr::ExportStar { ns: 0 },
        Instr::ReexportBinding {
            name: 0,
            ns: 0,
            src_name: 0,
        },
        Instr::DefineOwnProp {
            obj: 0,
            key: 0,
            val: 0,
        },
        Instr::DefineDataProp {
            obj: 0,
            key: 0,
            val: 0,
        },
        Instr::ToPropKey { dst: 0, src: 0 },
        Instr::AllocPrivateBrand { dst: 0 },
        Instr::GetTemplateObject { dst: 0, site_id: 0 },
        Instr::MakeSuppressedError {
            dst: 0,
            error: 0,
            suppressed: 0,
        },
        Instr::SetFunctionName {
            func: 0,
            key: 0,
            prefix: 0,
        },
        Instr::DefineMethod {
            obj: 0,
            key: 0,
            func: 0,
            kind: 0,
        },
        Instr::ObjectRest {
            dst: 0,
            src: 0,
            excluded: 0,
        },
        Instr::DirectEval {
            dst: 0,
            callee: 0,
            args_start: 0,
            argc: 0,
            ctx: 0,
        },
        Instr::CoerceThis,
        Instr::ToNumeric { dst: 0, src: 0 },
        Instr::AddDisposable {
            dst: 0,
            src: 0,
            is_async: false,
        },
    ];
    const HIGH_SAMPLES: [Instr; HIGH_OPCODES.len()] = [
        Instr::DeclareGlobals { decls: 0 },
        Instr::DeleteGlobal { dst: 0, name: 0 },
        Instr::InitGlobal { name: 0, src: 0 },
        Instr::LoadEmpty { dst: 0 },
        Instr::CheckTdz { src: 0, name: 0 },
        Instr::GetSuperBase { dst: 0 },
        Instr::GetSuperRef {
            dst: 0,
            base: 0,
            key: 0,
        },
        Instr::SetSuperRef {
            base: 0,
            key: 0,
            val: 0,
            strict: 0,
        },
        Instr::ThrowReferenceError { msg: 0 },
        Instr::ToElemKey { obj: 0, key: 0 },
        Instr::DynamicImportSource {
            dst: 0,
            spec: 0,
            opts: 0,
        },
        Instr::DynamicImportDefer {
            dst: 0,
            spec: 0,
            opts: 0,
        },
        Instr::SuperCallFrom {
            dst: 0,
            func: 0,
            args_start: 0,
            argc: 0,
        },
        Instr::ForInHas {
            state: 0,
            obj: 0,
            key: 0,
            idx: 0,
        },
        Instr::NewDecoratorContext {
            dst: 0,
            name: 0,
            inits: 0,
            kind: 0,
        },
        Instr::RunInitializers {
            list: 0,
            this_reg: 0,
            val: 0,
            chain: 0,
        },
        Instr::CloseDecoratorContext { ctx: 0 },
        Instr::NewRegExpUtf16 {
            dst: 0,
            pattern: 0,
            flags: 0,
        },
        Instr::ConstructSpread {
            dst: 0,
            callee: 0,
            args_arr: 0,
        },
    ];

    let mut i = 0;
    while i < OPCODE_COUNT {
        assert!(tag_of(&SAMPLES[i]) == i as u8);
        verify_variant(SAMPLES[i]);
        i += 1;
    }
    let mut i = 0;
    while i < HIGH_OPCODES.len() {
        assert!(i == 0 || HIGH_OPCODES[i - 1] < HIGH_OPCODES[i]);
        assert!(tag_of(&HIGH_SAMPLES[i]) == HIGH_OPCODES[i]);
        verify_variant(HIGH_SAMPLES[i]);
        i += 1;
    }
};

#[cfg(not(target_endian = "little"))]
#[inline(always)]
unsafe fn read_instr_u16(base: *const u8, off: usize) -> u16 {
    // SAFETY: `base` is 4-byte aligned (`align_of::<Instr>() == 4`), `off` is 2-byte aligned,
    // and the compile-time layout check verifies an initialized `u16`/`i16` field at `off`.
    unsafe { base.add(off).cast::<u16>().read() }
}

#[cfg(not(target_endian = "little"))]
#[inline(always)]
unsafe fn read_instr_u32(base: *const u8, off: usize) -> u32 {
    // SAFETY: `base` is 4-byte aligned (`align_of::<Instr>() == 4`), `off` is 4-byte aligned,
    // and the compile-time layout check verifies an initialized `u32`/`i32` field at `off`.
    unsafe { base.add(off).cast::<u32>().read() }
}

#[cfg(not(target_endian = "little"))]
#[inline(always)]
unsafe fn write_le_u16(dst: *mut u8, off: usize, v: u16) {
    // SAFETY: Caller guarantees at least `MAX_INSTR_BYTES` writable bytes starting at `dst`.
    unsafe {
        dst.add(off).cast::<u16>().write_unaligned(v.to_le());
    }
}

#[inline(always)]
unsafe fn write_le_u32(dst: *mut u8, off: usize, v: u32) {
    // SAFETY: Caller guarantees at least `MAX_INSTR_BYTES` writable bytes starting at `dst`.
    unsafe {
        dst.add(off).cast::<u32>().write_unaligned(v.to_le());
    }
}

#[inline(always)]
unsafe fn write_le_u64(dst: *mut u8, off: usize, v: u64) {
    // SAFETY: Caller guarantees at least `MAX_INSTR_BYTES` writable bytes starting at `dst`.
    unsafe {
        dst.add(off).cast::<u64>().write_unaligned(v.to_le());
    }
}

#[cfg(test)]
#[inline(always)]
fn encode_instr(w: &mut BufWriter<'_>, instr: &Instr) {
    #[cfg(debug_assertions)]
    debug_assert!(unsafe { w.end.offset_from(w.ptr) } >= MAX_INSTR_BYTES as isize);
    // SAFETY: Caller pre-allocated at least `MAX_INSTR_BYTES` writable bytes at `w.ptr`.
    w.ptr = unsafe { encode_instr_at(w.ptr, instr) };
    #[cfg(debug_assertions)]
    debug_assert!(unsafe { w.end.offset_from(w.ptr) } >= BUF_SLACK_BYTES as isize);
}

/// Encodes one instruction at `dst` and returns the advanced output pointer.
///
/// # Safety
/// `dst` must have at least `MAX_INSTR_BYTES` (`17`) writable bytes and must not overlap `instr`.
#[inline(always)]
unsafe fn encode_instr_at(dst: *mut u8, instr: &Instr) -> *mut u8 {
    let base = (instr as *const Instr).cast::<u8>();
    // SAFETY: `Instr` is `#[repr(C, u8)]`, so byte 0 is always the initialized `u8` wire opcode.
    let op = unsafe { *base };

    // SAFETY: Compile-time layout assertions verify that every opcode's initialized fields match
    // `ENCODE_META`. Using `MaybeUninit<u8>` copies avoids typed reads of enum padding; only the
    // initialized `dst[0..len]` bytes are committed when `dst` advances by `len`, while overshoot
    // bytes stay strictly within `dst[0..MAX_INSTR_BYTES]` (`1 + BUF_SLACK_BYTES >= 17`).
    #[cfg(target_endian = "little")]
    unsafe {
        let meta = ENCODE_META[op as usize];
        let src = (instr as *const Instr).cast::<MaybeUninit<u8>>();
        let out = dst.cast::<MaybeUninit<u8>>();
        if (meta as i8) > 0 {
            dst.write(op);
            ptr::copy_nonoverlapping(src.add(4), out.add(1), 16);
            return dst.add(meta as usize);
        }
        if meta != 0 {
            dst.write(op);
            ptr::copy_nonoverlapping(src.add(4), out.add(1), 2);
            ptr::copy_nonoverlapping(src.add(8), out.add(3), 8);
            if (meta & ENCODE_SET_PROP_FLAG) != 0 {
                ptr::copy_nonoverlapping(src.add(16), out.add(9), 4);
            }
            return dst.add((meta & ENCODE_LEN_MASK) as usize);
        }
        let len = encode_rare_instr(dst, instr);
        dst.add(len)
    }

    // SAFETY: Compile-time layout assertions verify that every opcode in each arm has
    // initialized fields at the exact RFC-2195 offsets read below, and `dst` has at least
    // `MAX_INSTR_BYTES` writable bytes.
    #[cfg(not(target_endian = "little"))]
    unsafe {
        let len = dispatch_op_shape!(
            op,
            empty => {
                write_le_u64(dst, 0, op as u64);
                1
            },
            u16 => {
                let a = read_instr_u16(base, 4) as u64;
                write_le_u64(dst, 0, (op as u64) | (a << 8));
                3
            },
            u32 => {
                let a = read_instr_u32(base, 4) as u64;
                write_le_u64(dst, 0, (op as u64) | (a << 8));
                5
            },
            u16x2 => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u16(base, 6) as u64;
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24));
                5
            },
            u16x3 => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u16(base, 6) as u64;
                let c = read_instr_u16(base, 8) as u64;
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24) | (c << 40));
                7
            },
            u16_u32 => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u32(base, 8) as u64;
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24));
                7
            },
            u32_u16 => {
                let a = read_instr_u32(base, 4) as u64;
                let b = read_instr_u16(base, 8) as u64;
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 40));
                7
            },
            u16x2_u32 => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u16(base, 6) as u64;
                let c = read_instr_u32(base, 8);
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24));
                write_le_u32(dst, 5, c);
                9
            },
            u16x4 => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u16(base, 6) as u64;
                let c = read_instr_u16(base, 8) as u64;
                let d = read_instr_u16(base, 10);
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24) | (c << 40));
                write_le_u16(dst, 7, d);
                9
            },
            u16_u32_u16 => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u32(base, 8) as u64;
                let c = read_instr_u16(base, 12);
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24));
                write_le_u16(dst, 7, c);
                9
            },
            u16_u32_u16x2 => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u32(base, 8) as u64;
                let c = read_instr_u16(base, 12) as u32;
                let d = read_instr_u16(base, 14) as u32;
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24));
                write_le_u32(dst, 7, c | (d << 16));
                11
            },
            get_prop => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u16(base, 6) as u64;
                let c = read_instr_u32(base, 8) as u64;
                let d = read_instr_u32(base, 12) as u64;
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24));
                write_le_u64(dst, 5, c | (d << 32));
                13
            },
            set_prop => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u32(base, 8) as u64;
                let c = read_instr_u16(base, 12) as u64;
                let d = read_instr_u32(base, 16) as u64;
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24));
                write_le_u64(dst, 7, c | (d << 16));
                13
            },
            call_method => {
                let a = read_instr_u16(base, 4) as u64;
                let b = read_instr_u16(base, 6) as u64;
                let c = read_instr_u32(base, 8) as u64;
                let d = read_instr_u16(base, 12) as u64;
                let e = read_instr_u16(base, 14) as u64;
                let f = read_instr_u32(base, 16);
                write_le_u64(dst, 0, (op as u64) | (a << 8) | (b << 24));
                write_le_u64(dst, 5, c | (d << 32) | (e << 48));
                write_le_u32(dst, 13, f);
                17
            },
            rare | invalid => encode_rare_instr(dst, instr),
        );
        dst.add(len)
    }
}

/// Encodes a rare or boolean-bearing instruction directly at `dst` and returns its wire byte
/// length. Taking `dst` by value (rather than `&mut BufWriter`) keeps `BufWriter::ptr` in a
/// register across the hot `encode_function` loop.
///
/// # Safety
/// `dst` must have at least `MAX_INSTR_BYTES + BUF_SLACK_BYTES` writable bytes.
#[cold]
#[inline(never)]
unsafe fn encode_rare_instr(dst: *mut u8, instr: &Instr) -> usize {
    // SAFETY: Caller guarantees `dst` has room for the instruction plus `BUF_SLACK_BYTES`.
    unsafe {
        match *instr {
            Instr::DefineAccessor {
                obj,
                key,
                func,
                is_setter,
            } => {
                write_le_u64(
                    dst,
                    0,
                    74u64
                        | ((obj as u64) << 8)
                        | ((key as u64) << 24)
                        | ((func as u64) << 40)
                        | (u64::from(is_setter) << 56),
                );
                8
            }
            Instr::DefinePrivate {
                obj,
                brand,
                slot_id,
                val,
                kind,
            } => {
                write_le_u64(dst, 0, 87u64 | ((obj as u64) << 8) | ((brand as u64) << 24));
                write_le_u64(
                    dst,
                    5,
                    (slot_id as u64) | ((val as u64) << 32) | ((kind as u64) << 48),
                );
                12
            }
            Instr::GetPrivate {
                dst: a,
                obj,
                brand,
                slot_id,
            } => {
                write_le_u64(
                    dst,
                    0,
                    88u64 | ((a as u64) << 8) | ((obj as u64) << 24) | ((brand as u64) << 40),
                );
                write_le_u32(dst, 7, slot_id);
                11
            }
            Instr::SetPrivate {
                obj,
                brand,
                slot_id,
                val,
            } => {
                write_le_u64(dst, 0, 89u64 | ((obj as u64) << 8) | ((brand as u64) << 24));
                write_le_u64(dst, 5, (slot_id as u64) | ((val as u64) << 32));
                11
            }
            Instr::HasPrivate {
                dst: a,
                obj,
                brand,
                slot_id,
            } => {
                write_le_u64(
                    dst,
                    0,
                    90u64 | ((a as u64) << 8) | ((obj as u64) << 24) | ((brand as u64) << 40),
                );
                write_le_u32(dst, 7, slot_id);
                11
            }
            Instr::Dispose { reg, is_async } => {
                write_le_u64(
                    dst,
                    0,
                    95u64 | ((reg as u64) << 8) | (u64::from(is_async) << 24),
                );
                4
            }
            Instr::CallWithThis {
                dst: a,
                callee,
                this_reg,
                args_start,
                argc,
            } => {
                write_le_u64(
                    dst,
                    0,
                    97u64 | ((a as u64) << 8) | ((callee as u64) << 24) | ((this_reg as u64) << 40),
                );
                write_le_u32(dst, 7, (args_start as u32) | ((argc as u32) << 16));
                11
            }
            Instr::DirectEval {
                dst: a,
                callee,
                args_start,
                argc,
                ctx,
            } => {
                write_le_u64(dst, 0, 119u64 | ((a as u64) << 8) | ((callee as u64) << 24));
                write_le_u64(
                    dst,
                    5,
                    (args_start as u64) | ((argc as u64) << 16) | ((ctx as u64) << 32),
                );
                13
            }
            Instr::GetIterator {
                dst: a,
                src,
                is_async,
            } => {
                write_le_u64(
                    dst,
                    0,
                    98u64 | ((a as u64) << 8) | ((src as u64) << 24) | (u64::from(is_async) << 40),
                );
                6
            }
            Instr::AddDisposable {
                dst: a,
                src,
                is_async,
            } => {
                write_le_u64(
                    dst,
                    0,
                    122u64 | ((a as u64) << 8) | ((src as u64) << 24) | (u64::from(is_async) << 40),
                );
                6
            }
            Instr::NewRegExp {
                dst: a,
                pattern,
                flags,
            }
            | Instr::NewRegExpUtf16 {
                dst: a,
                pattern,
                flags,
            } => {
                let op = if matches!(instr, Instr::NewRegExpUtf16 { .. }) {
                    240
                } else {
                    103
                };
                write_le_u64(dst, 0, op | ((a as u64) << 8) | ((pattern as u64) << 24));
                write_le_u32(dst, 7, flags);
                11
            }
            Instr::ImportModule {
                dst: a,
                spec,
                is_json,
                is_defer,
            } => {
                write_le_u64(
                    dst,
                    0,
                    104u64
                        | ((a as u64) << 8)
                        | ((spec as u64) << 24)
                        | (u64::from(import_flags(is_json, is_defer)) << 56),
                );
                8
            }
            Instr::ReexportBinding { name, ns, src_name } => {
                write_le_u64(dst, 0, 109u64 | ((name as u64) << 8) | ((ns as u64) << 40));
                write_le_u32(dst, 7, src_name);
                11
            }
            _ => unreachable!("non-rare instruction dispatched to encode_rare_instr"),
        }
    }
}

/// Decodes one constant value from `buf` directly into `dst`, returning the encoded byte length
/// (`1..=MAX_CONST_BYTES`) or an error for an unknown tag or invalid string/BigInt/UTF-16 literal.
///
/// # Safety
/// `dst` must be valid for writes.
#[inline(always)]
unsafe fn decode_const_into<const VALIDATE: bool>(
    buf: &[u8; MAX_CONST_BYTES],
    dst: *mut ConstValue,
    strings: &[String],
    max_const_str: &mut i64,
) -> Result<usize, DecodeErr> {
    macro_rules! emit {
        ($val:expr, $len:expr $(,)?) => {{
            // SAFETY: Caller guarantees `dst` is valid for writes.
            unsafe {
                dst.write($val);
            }
            Ok($len)
        }};
    }

    match buf[0] {
        0 => emit!(
            ConstValue::Int(i32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]])),
            5
        ),
        1 => emit!(
            ConstValue::Float(f64::from_le_bytes([
                buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7], buf[8],
            ])),
            9
        ),
        2 => {
            let idx = u32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]]);
            if VALIDATE {
                *max_const_str = (*max_const_str).max(idx as i64);
            }
            emit!(ConstValue::Str(idx), 5)
        }
        3 => emit!(ConstValue::Bool(buf[1] != 0), 2),
        4 => emit!(ConstValue::Null, 1),
        5 => emit!(ConstValue::Undefined, 1),
        6 => {
            let idx = u32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]]);
            if VALIDATE && !is_valid_bigint_const(strings, idx) {
                return Err(DecodeErr::Invalid("invalid BigInt constant"));
            }
            emit!(ConstValue::BigInt(idx), 5)
        }
        7 => {
            let idx = u32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]]);
            if !is_valid_utf16_const(strings, idx) {
                return Err(DecodeErr::InvalidUtf16Literal);
            }
            emit!(ConstValue::Utf16(idx), 5)
        }
        tag => {
            cold_path();
            Err(DecodeErr::UnknownConstTag(tag))
        }
    }
}

#[cold]
#[inline(never)]
fn decode_const_tail<const VALIDATE: bool>(
    cur: &mut Reader<'_>,
    strings: &[String],
    max_const_str: &mut i64,
) -> Result<ConstValue, DecodeErr> {
    let rem = cur.rest.len();
    if rem == 0 {
        return Err(DecodeErr::Eof);
    }
    let mut tmp = [0u8; MAX_CONST_BYTES];
    tmp[..rem].copy_from_slice(cur.rest);
    let len = match tmp[0] {
        0 | 2 | 6 | 7 => 5,
        1 => 9,
        3 => 2,
        4 | 5 => 1,
        tag => return Err(DecodeErr::UnknownConstTag(tag)),
    };
    let Some(tail) = cur.rest.get(len..) else {
        return Err(DecodeErr::Eof);
    };
    let mut slot = MaybeUninit::<ConstValue>::uninit();
    // SAFETY: `slot` is valid for writes.
    let decoded_len =
        unsafe { decode_const_into::<VALIDATE>(&tmp, slot.as_mut_ptr(), strings, max_const_str)? };
    debug_assert_eq!(decoded_len, len);
    cur.rest = tail;
    // SAFETY: `decode_const_into` initialized `slot` on `Ok`.
    Ok(unsafe { slot.assume_init() })
}

#[inline(always)]
fn read_u16_at(buf: &[u8; MAX_INSTR_BYTES], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn read_u32_at(buf: &[u8; MAX_INSTR_BYTES], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
unsafe fn read_u16_ptr(p: *const u8, off: usize) -> u16 {
    // SAFETY: Caller guarantees `off + 2` readable bytes starting at `p`.
    u16::from_le(unsafe { p.add(off).cast::<u16>().read_unaligned() })
}

#[inline(always)]
unsafe fn read_u32_ptr(p: *const u8, off: usize) -> u32 {
    // SAFETY: Caller guarantees `off + 4` readable bytes starting at `p`.
    u32::from_le(unsafe { p.add(off).cast::<u32>().read_unaligned() })
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn read_u64_ptr(p: *const u8, off: usize) -> u64 {
    // SAFETY: Caller guarantees `off + 8` readable bytes starting at `p`.
    unsafe { p.add(off).cast::<u64>().read_unaligned() }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn read_u128_ptr(p: *const u8, off: usize) -> u128 {
    // SAFETY: Caller guarantees `off + 16` readable bytes starting at `p`.
    unsafe { p.add(off).cast::<u128>().read_unaligned() }
}

#[inline(always)]
unsafe fn write_instr_tag(out: *mut u8, op: u8) {
    // SAFETY: `out` is 4-byte aligned (`align_of::<Instr>() == 4`) and bytes `0..4` hold the
    // `u8` tag at offset 0 followed by 3 bytes of enum padding.
    unsafe {
        out.cast::<u32>().write(u32::from_ne_bytes([op, 0, 0, 0]));
    }
}

#[cfg(not(target_endian = "little"))]
#[inline(always)]
unsafe fn write_instr_u16(out: *mut u8, off: usize, v: u16) {
    // SAFETY: `out` is 4-byte aligned and `off` is a verified 2-byte-aligned field offset.
    unsafe {
        out.add(off).cast::<u16>().write(v);
    }
}

#[inline(always)]
unsafe fn write_instr_u32(out: *mut u8, off: usize, v: u32) {
    // SAFETY: `out` is 4-byte aligned and `off` is a verified 4-byte-aligned field offset.
    unsafe {
        out.add(off).cast::<u32>().write(v);
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn write_instr_u64(out: *mut u8, off: usize, v: u64) {
    debug_assert!(off + 8 <= std::mem::size_of::<Instr>());
    // SAFETY: `out` points to an `Instr` (20 bytes) and `off + 8 <= 20`. `write_unaligned` is
    // required because `align_of::<Instr>() == 4`.
    unsafe {
        out.add(off).cast::<u64>().write_unaligned(v);
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn write_instr_u128(out: *mut u8, off: usize, v: u128) {
    debug_assert!(off + 16 <= std::mem::size_of::<Instr>());
    // SAFETY: `out` points to an `Instr` (20 bytes) and `off + 16 <= 20`. `write_unaligned` is
    // required because `align_of::<Instr>() == 4`.
    unsafe {
        out.add(off).cast::<u128>().write_unaligned(v);
    }
}

#[cold]
#[inline(never)]
unsafe fn decode_rare_instr_into<const VALIDATE: bool>(
    op: u8,
    buf: &[u8; MAX_INSTR_BYTES],
    dst: *mut Instr,
    bounds: &mut RareBounds,
) -> NonZeroUsize {
    macro_rules! nz {
        ($n:expr) => {
            const { NonZeroUsize::new($n).unwrap() }
        };
    }

    let (instr, len) = match op {
        74 => {
            let obj = read_u16_at(buf, 1);
            let key = read_u16_at(buf, 3);
            let func = read_u16_at(buf, 5);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(obj.max(key).max(func) as i32);
            }
            (
                Instr::DefineAccessor {
                    obj,
                    key,
                    func,
                    is_setter: buf[7] != 0,
                },
                nz!(8),
            )
        }
        87 => {
            let obj = read_u16_at(buf, 1);
            let brand = read_u16_at(buf, 3);
            let val = read_u16_at(buf, 9);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(obj.max(brand).max(val) as i32);
            }
            (
                Instr::DefinePrivate {
                    obj,
                    brand,
                    slot_id: read_u32_at(buf, 5),
                    val,
                    kind: buf[11],
                },
                nz!(12),
            )
        }
        88 => {
            let reg_dst = read_u16_at(buf, 1);
            let obj = read_u16_at(buf, 3);
            let brand = read_u16_at(buf, 5);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(reg_dst.max(obj).max(brand) as i32);
            }
            (
                Instr::GetPrivate {
                    dst: reg_dst,
                    obj,
                    brand,
                    slot_id: read_u32_at(buf, 7),
                },
                nz!(11),
            )
        }
        89 => {
            let obj = read_u16_at(buf, 1);
            let brand = read_u16_at(buf, 3);
            let val = read_u16_at(buf, 9);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(obj.max(brand).max(val) as i32);
            }
            (
                Instr::SetPrivate {
                    obj,
                    brand,
                    slot_id: read_u32_at(buf, 5),
                    val,
                },
                nz!(11),
            )
        }
        90 => {
            let reg_dst = read_u16_at(buf, 1);
            let obj = read_u16_at(buf, 3);
            let brand = read_u16_at(buf, 5);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(reg_dst.max(obj).max(brand) as i32);
            }
            (
                Instr::HasPrivate {
                    dst: reg_dst,
                    obj,
                    brand,
                    slot_id: read_u32_at(buf, 7),
                },
                nz!(11),
            )
        }
        95 => {
            let reg = read_u16_at(buf, 1);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(reg as i32);
            }
            (
                Instr::Dispose {
                    reg,
                    is_async: buf[3] != 0,
                },
                nz!(4),
            )
        }
        97 => {
            let reg_dst = read_u16_at(buf, 1);
            let callee = read_u16_at(buf, 3);
            let this_reg = read_u16_at(buf, 5);
            let args_start = read_u16_at(buf, 7);
            let argc = read_u16_at(buf, 9);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(
                    (reg_dst.max(callee).max(this_reg) as i32).max(args_max_reg(args_start, argc)),
                );
            }
            (
                Instr::CallWithThis {
                    dst: reg_dst,
                    callee,
                    this_reg,
                    args_start,
                    argc,
                },
                nz!(11),
            )
        }
        119 => {
            let reg_dst = read_u16_at(buf, 1);
            let callee = read_u16_at(buf, 3);
            let args_start = read_u16_at(buf, 5);
            let argc = read_u16_at(buf, 7);
            let ctx = read_u32_at(buf, 9);
            if VALIDATE {
                bounds.max_reg = bounds
                    .max_reg
                    .max((reg_dst.max(callee) as i32).max(args_max_reg(args_start, argc)));
                bounds.max_str = bounds.max_str.max(ctx as i64);
            }
            (
                Instr::DirectEval {
                    dst: reg_dst,
                    callee,
                    args_start,
                    argc,
                    ctx,
                },
                nz!(13),
            )
        }
        98 => {
            let reg_dst = read_u16_at(buf, 1);
            let src = read_u16_at(buf, 3);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(reg_dst.max(src) as i32);
            }
            (
                Instr::GetIterator {
                    dst: reg_dst,
                    src,
                    is_async: buf[5] != 0,
                },
                nz!(6),
            )
        }
        122 => {
            let reg_dst = read_u16_at(buf, 1);
            let src = read_u16_at(buf, 3);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(reg_dst.max(src) as i32);
            }
            (
                Instr::AddDisposable {
                    dst: reg_dst,
                    src,
                    is_async: buf[5] != 0,
                },
                nz!(6),
            )
        }
        103 => {
            let reg_dst = read_u16_at(buf, 1);
            let pattern = read_u32_at(buf, 3);
            let flags = read_u32_at(buf, 7);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(reg_dst as i32);
                bounds.max_str = bounds.max_str.max(pattern.max(flags) as i64);
            }
            (
                Instr::NewRegExp {
                    dst: reg_dst,
                    pattern,
                    flags,
                },
                nz!(11),
            )
        }
        240 => {
            let reg_dst = read_u16_at(buf, 1);
            let pattern = read_u32_at(buf, 3);
            let flags = read_u32_at(buf, 7);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(reg_dst as i32);
                bounds.max_const = bounds.max_const.max(pattern as i64);
                bounds.max_str = bounds.max_str.max(flags as i64);
            }
            (
                Instr::NewRegExpUtf16 {
                    dst: reg_dst,
                    pattern,
                    flags,
                },
                nz!(11),
            )
        }
        104 => {
            let reg_dst = read_u16_at(buf, 1);
            let spec = read_u32_at(buf, 3);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(reg_dst as i32);
                bounds.max_str = bounds.max_str.max(spec as i64);
            }
            (
                Instr::ImportModule {
                    dst: reg_dst,
                    spec,
                    is_json: buf[7] & IMPORT_JSON_BIT != 0,
                    is_defer: buf[7] & IMPORT_DEFER_BIT != 0,
                },
                nz!(8),
            )
        }
        109 => {
            let name = read_u32_at(buf, 1);
            let ns = read_u16_at(buf, 5);
            let src_name = read_u32_at(buf, 7);
            if VALIDATE {
                bounds.max_reg = bounds.max_reg.max(ns as i32);
                bounds.max_str = bounds.max_str.max(name as i64);
                if src_name != MODULE_NAME_ALL && src_name != MODULE_NAME_DEFERRED {
                    bounds.max_str = bounds.max_str.max(src_name as i64);
                }
            }
            (Instr::ReexportBinding { name, ns, src_name }, nz!(11))
        }
        _ => unreachable!("non-rare opcode dispatched to decode_rare_instr_into"),
    };
    // SAFETY: Caller guarantees `dst` is valid for writes.
    unsafe {
        dst.write(instr);
    }
    len
}

/// Decodes one instruction at `p` into `dst` and evaluates to its wire length (`1..=17`).
///
/// Switching directly on `op` with explicit integer literals (no `..=` ranges) gives LLVM a
/// single dense jump table pointing directly to 12 compact shape blocks on little-endian targets
/// while keeping each arm's byte length a compile-time constant so the CPU can speculate input
/// pointer advancement.
///
/// The eight `<= 11`-byte shapes read at most `FAST_TAIL_MARGIN` (`11`) bytes starting at `p`.
/// The four wider shapes (`get_prop`, `set_prop`, `call_method`, `rare`) execute `$check_wide`
/// before reading beyond byte 11, and unknown opcodes execute `$on_invalid` directly so the hot
/// decode loop needs no per-instruction `len == 0` branch.
#[cfg(target_endian = "little")]
macro_rules! decode_instr_step {
    (
        $p:expr,
        $dst:expr,
        check_wide => $check_wide:expr,
        on_invalid => |$invalid_op:ident| $on_invalid:expr $(,)?
    ) => {{
        let p: *const u8 = $p;
        let dst: *mut Instr = $dst;
        let op = *p;
        let out = dst.cast::<u8>();
        dispatch_le_decode_shape!(
            op,
            empty => {
                write_instr_tag(out, op);
                1usize
            },
            u16 => {
                let a = read_u16_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((a as u64) << 32));
                3usize
            },
            payload4 => {
                let ab = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((ab as u64) << 32));
                5usize
            },
            payload6 => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                7usize
            },
            u16_u32 => {
                let ab = read_u64_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | (ab << 32));
                write_instr_u32(out, 8, (ab >> 16) as u32);
                7usize
            },
            payload8 => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                9usize
            },
            u16_u32_u16 => {
                let abc = read_u64_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | (abc << 32));
                write_instr_u64(out, 8, abc >> 16);
                9usize
            },
            u16_u32_u16x2 => {
                let a = read_u16_ptr(p, 1);
                let bcd = read_u64_ptr(p, 3);
                write_instr_u64(out, 0, (op as u64) | ((a as u64) << 32));
                write_instr_u64(out, 8, bcd);
                11usize
            },
            get_prop => {
                $check_wide;
                let payload = read_u128_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u128(out, 4, payload);
                13usize
            },
            set_prop => {
                $check_wide;
                let okv = read_u64_ptr(p, 1);
                let ic = read_u32_ptr(p, 9);
                write_instr_u64(out, 0, (op as u64) | (okv << 32));
                write_instr_u64(out, 8, okv >> 16);
                write_instr_u32(out, 16, ic);
                13usize
            },
            call_method => {
                $check_wide;
                let payload = read_u128_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u128(out, 4, payload);
                17usize
            },
            rare => {
                $check_wide;
                let buf = &*p.cast::<[u8; MAX_INSTR_BYTES]>();
                let mut rare_bounds = RareBounds::new();
                decode_rare_instr_into::<false>(op, buf, dst, &mut rare_bounds).get()
            },
            invalid => {
                let $invalid_op = op;
                $on_invalid
            },
        )
    }};
}

#[cfg(not(target_endian = "little"))]
macro_rules! decode_instr_step {
    (
        $p:expr,
        $dst:expr,
        check_wide => $check_wide:expr,
        on_invalid => |$invalid_op:ident| $on_invalid:expr $(,)?
    ) => {{
        let p: *const u8 = $p;
        let dst: *mut Instr = $dst;
        let op = *p;
        let out = dst.cast::<u8>();
        dispatch_op_shape!(
            op,
            empty => {
                write_instr_tag(out, op);
                1usize
            },
            u16 => {
                let a = read_u16_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                3usize
            },
            u32 => {
                let a = read_u32_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u32(out, 4, a);
                5usize
            },
            u16x2 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                5usize
            },
            u16x3 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                7usize
            },
            u16_u32 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                7usize
            },
            u32_u16 => {
                let a = read_u32_ptr(p, 1);
                let b = read_u16_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u32(out, 4, a);
                write_instr_u16(out, 8, b);
                7usize
            },
            u16x2_u32 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u32_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u32(out, 8, c);
                9usize
            },
            u16x4 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                let d = read_u16_ptr(p, 7);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                write_instr_u16(out, 10, d);
                9usize
            },
            u16_u32_u16 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                let c = read_u16_ptr(p, 7);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                write_instr_u16(out, 12, c);
                9usize
            },
            u16_u32_u16x2 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                let c = read_u16_ptr(p, 7);
                let d = read_u16_ptr(p, 9);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                write_instr_u16(out, 12, c);
                write_instr_u16(out, 14, d);
                11usize
            },
            get_prop => {
                $check_wide;
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u32_ptr(p, 5);
                let d = read_u32_ptr(p, 9);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u32(out, 8, c);
                write_instr_u32(out, 12, d);
                13usize
            },
            set_prop => {
                $check_wide;
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                let c = read_u16_ptr(p, 7);
                let d = read_u32_ptr(p, 9);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                write_instr_u16(out, 12, c);
                write_instr_u32(out, 16, d);
                13usize
            },
            call_method => {
                $check_wide;
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u32_ptr(p, 5);
                let d = read_u16_ptr(p, 9);
                let e = read_u16_ptr(p, 11);
                let f = read_u32_ptr(p, 13);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u32(out, 8, c);
                write_instr_u16(out, 12, d);
                write_instr_u16(out, 14, e);
                write_instr_u32(out, 16, f);
                17usize
            },
            rare => {
                $check_wide;
                let buf = &*p.cast::<[u8; MAX_INSTR_BYTES]>();
                let mut rare_bounds = RareBounds::new();
                decode_rare_instr_into::<false>(op, buf, dst, &mut rare_bounds).get()
            },
            invalid => {
                let $invalid_op = op;
                $on_invalid
            },
        )
    }};
}

/// Decodes and validates one instruction at `p` into `dst`, updating the running operand bounds
/// directly from the decoded registers and evaluating to its wire length (`1..=17`).
#[cfg(target_endian = "little")]
macro_rules! decode_instr_validate_step {
    (
        $p:expr,
        $dst:expr,
        fn_idx => $fn_idx:expr,
        deferred => $deferred:expr,
        max_reg => $max_reg:expr,
        max_cell => $max_cell:expr,
        max_upval => $max_upval:expr,
        max_str => $max_str:expr,
        max_pc => $max_pc:expr,
        max_const => $max_const:expr,
        max_ic => $max_ic:expr,
        max_proto => $max_proto:expr,
        max_site => $max_site:expr,
        check_wide => $check_wide:expr,
        on_invalid => |$invalid_op:ident| $on_invalid:expr $(,)?
    ) => {{
        let p: *const u8 = $p;
        let dst: *mut Instr = $dst;
        let op = *p;
        let out = dst.cast::<u8>();
        dispatch_op_decode_validate!(
            op,
            empty => {
                write_instr_tag(out, op);
                1usize
            },
            u16_reg => {
                let a = read_u16_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((a as u64) << 32));
                $max_reg = $max_reg.max(a as i32);
                3usize
            },
            u16_cell => {
                let a = read_u16_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((a as u64) << 32));
                $max_cell = $max_cell.max(a as i32);
                3usize
            },
            u32_pc => {
                let a = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((a as u64) << 32));
                $max_pc = $max_pc.max(a as i64);
                5usize
            },
            u32_str => {
                let a = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((a as u64) << 32));
                $max_str = $max_str.max(a as i64);
                5usize
            },
            u16x2_reg2 => {
                let ab = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((ab as u64) << 32));
                let a = ab as u16;
                let b = (ab >> 16) as u16;
                $max_reg = $max_reg.max(a.max(b) as i32);
                5usize
            },
            u16x2_reg1 => {
                let ab = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((ab as u64) << 32));
                $max_reg = $max_reg.max((ab as u16) as i32);
                5usize
            },
            u16x2_reg_upval => {
                let ab = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((ab as u64) << 32));
                $max_reg = $max_reg.max((ab as u16) as i32);
                $max_upval = $max_upval.max(((ab >> 16) as u16) as i32);
                5usize
            },
            u16x2_upval_reg => {
                let ab = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((ab as u64) << 32));
                $max_upval = $max_upval.max((ab as u16) as i32);
                $max_reg = $max_reg.max(((ab >> 16) as u16) as i32);
                5usize
            },
            u16x2_reg_cell => {
                let ab = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((ab as u64) << 32));
                $max_reg = $max_reg.max((ab as u16) as i32);
                $max_cell = $max_cell.max(((ab >> 16) as u16) as i32);
                5usize
            },
            u16x2_cell_reg => {
                let ab = read_u32_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | ((ab as u64) << 32));
                $max_cell = $max_cell.max((ab as u16) as i32);
                $max_reg = $max_reg.max(((ab >> 16) as u16) as i32);
                5usize
            },
            u16x3_reg3 => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u16;
                $max_reg = $max_reg.max(a.max(b).max(c) as i32);
                7usize
            },
            u16x3_reg2 => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                $max_reg = $max_reg.max(a.max(b) as i32);
                7usize
            },
            u16x3_reg_regs => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u16;
                $max_reg = $max_reg.max((a as i32).max(regs_max_reg(b, c)));
                7usize
            },
            u16x3_reg_args => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u16;
                $max_reg = $max_reg.max((a as i32).max(args_max_reg(b, c)));
                7usize
            },
            u16x3_reg2_optreg => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u16;
                $max_reg = $max_reg.max((a.max(b) as i32).max(opt_reg_max(c)));
                7usize
            },
            u32_u16_str_reg => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u32;
                let b = (payload >> 32) as u16;
                $max_str = $max_str.max(a as i64);
                $max_reg = $max_reg.max(b as i32);
                7usize
            },
            u16_u32_reg_const => {
                let ab = read_u64_ptr(p, 1);
                let b = (ab >> 16) as u32;
                write_instr_u64(out, 0, (op as u64) | (ab << 32));
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max((ab as u16) as i32);
                $max_const = $max_const.max(b as i64);
                7usize
            },
            u16_u32_reg1 => {
                let ab = read_u64_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | (ab << 32));
                write_instr_u32(out, 8, (ab >> 16) as u32);
                $max_reg = $max_reg.max((ab as u16) as i32);
                7usize
            },
            u16_u32_reg_str => {
                let ab = read_u64_ptr(p, 1);
                let b = (ab >> 16) as u32;
                write_instr_u64(out, 0, (op as u64) | (ab << 32));
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max((ab as u16) as i32);
                $max_str = $max_str.max(b as i64);
                7usize
            },
            u16_u32_reg_pc => {
                let ab = read_u64_ptr(p, 1);
                let b = (ab >> 16) as u32;
                write_instr_u64(out, 0, (op as u64) | (ab << 32));
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max((ab as u16) as i32);
                $max_pc = $max_pc.max(b as i64);
                7usize
            },
            u16_u32_reg_proto => {
                let ab = read_u64_ptr(p, 1);
                let b = (ab >> 16) as u32;
                write_instr_u64(out, 0, (op as u64) | (ab << 32));
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max((ab as u16) as i32);
                $max_proto = $max_proto.max(b as i64);
                $deferred.push($fn_idx, b);
                7usize
            },
            u16_u32_reg_site => {
                let ab = read_u64_ptr(p, 1);
                let b = (ab >> 16) as u32;
                write_instr_u64(out, 0, (op as u64) | (ab << 32));
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max((ab as u16) as i32);
                $max_site = $max_site.max(b as i64);
                7usize
            },
            u16x2_u32_reg2_pc => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u32;
                $max_reg = $max_reg.max(a.max(b) as i32);
                $max_pc = $max_pc.max(c as i64);
                9usize
            },
            u16x2_u32_reg1_imm_pc => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let c = (payload >> 32) as u32;
                $max_reg = $max_reg.max(a as i32);
                $max_pc = $max_pc.max(c as i64);
                9usize
            },
            u16x2_u32_reg2_str => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u32;
                $max_reg = $max_reg.max(a.max(b) as i32);
                $max_str = $max_str.max(c as i64);
                9usize
            },
            u16x4_reg2_args => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u16;
                let d = (payload >> 48) as u16;
                $max_reg = $max_reg.max((a.max(b) as i32).max(args_max_reg(c, d)));
                9usize
            },
            u16x4_reg4 => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u16;
                let d = (payload >> 48) as u16;
                $max_reg = $max_reg.max(a.max(b).max(c.max(d)) as i32);
                9usize
            },
            u16x4_reg3 => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u16;
                $max_reg = $max_reg.max(a.max(b).max(c) as i32);
                9usize
            },
            u16x4_super_call_from => {
                let payload = read_u64_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u64(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u16;
                let d = (payload >> 48) as u16;
                $max_reg = $max_reg.max((a as i32).max(b as i32 + 1).max(args_max_reg(c, d)));
                9usize
            },
            u16_u32_u16_reg_str_reg => {
                let abc = read_u64_ptr(p, 1);
                write_instr_u64(out, 0, (op as u64) | (abc << 32));
                write_instr_u64(out, 8, abc >> 16);
                let a = abc as u16;
                let b = (abc >> 16) as u32;
                let c = (abc >> 48) as u16;
                $max_reg = $max_reg.max(a.max(c) as i32);
                $max_str = $max_str.max(b as i64);
                9usize
            },
            u16_u32_u16x2_call_known => {
                let a = read_u16_ptr(p, 1);
                let bcd = read_u64_ptr(p, 3);
                write_instr_u64(out, 0, (op as u64) | ((a as u64) << 32));
                write_instr_u64(out, 8, bcd);
                let b = bcd as u32;
                let c = (bcd >> 32) as u16;
                let d = (bcd >> 48) as u16;
                $max_reg = $max_reg.max((a as i32).max(args_max_reg(c, d)));
                $max_proto = $max_proto.max(b as i64);
                $deferred.push($fn_idx, b);
                11usize
            },
            u16_u32_u16x2_resolve_with => {
                let a = read_u16_ptr(p, 1);
                let bcd = read_u64_ptr(p, 3);
                write_instr_u64(out, 0, (op as u64) | ((a as u64) << 32));
                write_instr_u64(out, 8, bcd);
                let b = bcd as u32;
                let c = (bcd >> 32) as u16;
                let d = (bcd >> 48) as u16;
                $max_reg = $max_reg.max((a as i32).max(regs_max_reg(c, d)));
                $max_str = $max_str.max(b as i64);
                11usize
            },
            get_prop => {
                $check_wide;
                let payload = read_u128_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u128(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u32;
                let d = (payload >> 64) as u32;
                $max_reg = $max_reg.max(a.max(b) as i32);
                $max_str = $max_str.max(c as i64);
                $max_ic = $max_ic.max(d as i64);
                13usize
            },
            set_prop => {
                $check_wide;
                let okv = read_u64_ptr(p, 1);
                let ic = read_u32_ptr(p, 9);
                write_instr_u64(out, 0, (op as u64) | (okv << 32));
                write_instr_u64(out, 8, okv >> 16);
                write_instr_u32(out, 16, ic);
                let a = okv as u16;
                let b = (okv >> 16) as u32;
                let c = (okv >> 48) as u16;
                $max_reg = $max_reg.max(a.max(c) as i32);
                $max_str = $max_str.max(b as i64);
                $max_ic = $max_ic.max(ic as i64);
                13usize
            },
            call_method => {
                $check_wide;
                let payload = read_u128_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u128(out, 4, payload);
                let a = payload as u16;
                let b = (payload >> 16) as u16;
                let c = (payload >> 32) as u32;
                let d = (payload >> 64) as u16;
                let e = (payload >> 80) as u16;
                let f = (payload >> 96) as u32;
                $max_reg = $max_reg.max((a.max(b) as i32).max(args_max_reg(d, e)));
                $max_str = $max_str.max(c as i64);
                $max_ic = $max_ic.max(f as i64);
                17usize
            },
            rare => {
                $check_wide;
                let buf = &*p.cast::<[u8; MAX_INSTR_BYTES]>();
                let mut rare_bounds = RareBounds::new();
                let len = decode_rare_instr_into::<true>(op, buf, dst, &mut rare_bounds).get();
                $max_reg = $max_reg.max(rare_bounds.max_reg);
                $max_str = $max_str.max(rare_bounds.max_str);
                $max_const = $max_const.max(rare_bounds.max_const);
                len
            },
            invalid => {
                let $invalid_op = op;
                $on_invalid
            },
        )
    }};
}

#[cfg(not(target_endian = "little"))]
macro_rules! decode_instr_validate_step {
    (
        $p:expr,
        $dst:expr,
        fn_idx => $fn_idx:expr,
        deferred => $deferred:expr,
        max_reg => $max_reg:expr,
        max_cell => $max_cell:expr,
        max_upval => $max_upval:expr,
        max_str => $max_str:expr,
        max_pc => $max_pc:expr,
        max_const => $max_const:expr,
        max_ic => $max_ic:expr,
        max_proto => $max_proto:expr,
        max_site => $max_site:expr,
        check_wide => $check_wide:expr,
        on_invalid => |$invalid_op:ident| $on_invalid:expr $(,)?
    ) => {{
        let p: *const u8 = $p;
        let dst: *mut Instr = $dst;
        let op = *p;
        let out = dst.cast::<u8>();
        dispatch_op_decode_validate!(
            op,
            empty => {
                write_instr_tag(out, op);
                1usize
            },
            u16_reg => {
                let a = read_u16_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                $max_reg = $max_reg.max(a as i32);
                3usize
            },
            u16_cell => {
                let a = read_u16_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                $max_cell = $max_cell.max(a as i32);
                3usize
            },
            u32_pc => {
                let a = read_u32_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u32(out, 4, a);
                $max_pc = $max_pc.max(a as i64);
                5usize
            },
            u32_str => {
                let a = read_u32_ptr(p, 1);
                write_instr_tag(out, op);
                write_instr_u32(out, 4, a);
                $max_str = $max_str.max(a as i64);
                5usize
            },
            u16x2_reg2 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                $max_reg = $max_reg.max(a.max(b) as i32);
                5usize
            },
            u16x2_reg1 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                $max_reg = $max_reg.max(a as i32);
                5usize
            },
            u16x2_reg_upval => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                $max_reg = $max_reg.max(a as i32);
                $max_upval = $max_upval.max(b as i32);
                5usize
            },
            u16x2_upval_reg => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                $max_upval = $max_upval.max(a as i32);
                $max_reg = $max_reg.max(b as i32);
                5usize
            },
            u16x2_reg_cell => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                $max_reg = $max_reg.max(a as i32);
                $max_cell = $max_cell.max(b as i32);
                5usize
            },
            u16x2_cell_reg => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                $max_cell = $max_cell.max(a as i32);
                $max_reg = $max_reg.max(b as i32);
                5usize
            },
            u16x3_reg3 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                $max_reg = $max_reg.max(a.max(b).max(c) as i32);
                7usize
            },
            u16x3_reg2 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                $max_reg = $max_reg.max(a.max(b) as i32);
                7usize
            },
            u16x3_reg_regs => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                $max_reg = $max_reg.max((a as i32).max(regs_max_reg(b, c)));
                7usize
            },
            u16x3_reg_args => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                $max_reg = $max_reg.max((a as i32).max(args_max_reg(b, c)));
                7usize
            },
            u16x3_reg2_optreg => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                $max_reg = $max_reg.max((a.max(b) as i32).max(opt_reg_max(c)));
                7usize
            },
            u32_u16_str_reg => {
                let a = read_u32_ptr(p, 1);
                let b = read_u16_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u32(out, 4, a);
                write_instr_u16(out, 8, b);
                $max_str = $max_str.max(a as i64);
                $max_reg = $max_reg.max(b as i32);
                7usize
            },
            u16_u32_reg_const => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max(a as i32);
                $max_const = $max_const.max(b as i64);
                7usize
            },
            u16_u32_reg1 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max(a as i32);
                7usize
            },
            u16_u32_reg_str => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max(a as i32);
                $max_str = $max_str.max(b as i64);
                7usize
            },
            u16_u32_reg_pc => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max(a as i32);
                $max_pc = $max_pc.max(b as i64);
                7usize
            },
            u16_u32_reg_proto => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max(a as i32);
                $max_proto = $max_proto.max(b as i64);
                $deferred.push($fn_idx, b);
                7usize
            },
            u16_u32_reg_site => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                $max_reg = $max_reg.max(a as i32);
                $max_site = $max_site.max(b as i64);
                7usize
            },
            u16x2_u32_reg2_pc => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u32_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u32(out, 8, c);
                $max_reg = $max_reg.max(a.max(b) as i32);
                $max_pc = $max_pc.max(c as i64);
                9usize
            },
            u16x2_u32_reg1_imm_pc => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u32_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u32(out, 8, c);
                $max_reg = $max_reg.max(a as i32);
                $max_pc = $max_pc.max(c as i64);
                9usize
            },
            u16x2_u32_reg2_str => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u32_ptr(p, 5);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u32(out, 8, c);
                $max_reg = $max_reg.max(a.max(b) as i32);
                $max_str = $max_str.max(c as i64);
                9usize
            },
            u16x4_reg2_args => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                let d = read_u16_ptr(p, 7);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                write_instr_u16(out, 10, d);
                $max_reg = $max_reg.max((a.max(b) as i32).max(args_max_reg(c, d)));
                9usize
            },
            u16x4_reg4 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                let d = read_u16_ptr(p, 7);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                write_instr_u16(out, 10, d);
                $max_reg = $max_reg.max(a.max(b).max(c.max(d)) as i32);
                9usize
            },
            u16x4_reg3 => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                let d = read_u16_ptr(p, 7);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                write_instr_u16(out, 10, d);
                $max_reg = $max_reg.max(a.max(b).max(c) as i32);
                9usize
            },
            u16x4_super_call_from => {
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u16_ptr(p, 5);
                let d = read_u16_ptr(p, 7);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u16(out, 8, c);
                write_instr_u16(out, 10, d);
                $max_reg = $max_reg.max((a as i32).max(b as i32 + 1).max(args_max_reg(c, d)));
                9usize
            },
            u16_u32_u16_reg_str_reg => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                let c = read_u16_ptr(p, 7);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                write_instr_u16(out, 12, c);
                $max_reg = $max_reg.max(a.max(c) as i32);
                $max_str = $max_str.max(b as i64);
                9usize
            },
            u16_u32_u16x2_call_known => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                let c = read_u16_ptr(p, 7);
                let d = read_u16_ptr(p, 9);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                write_instr_u16(out, 12, c);
                write_instr_u16(out, 14, d);
                $max_reg = $max_reg.max((a as i32).max(args_max_reg(c, d)));
                $max_proto = $max_proto.max(b as i64);
                $deferred.push($fn_idx, b);
                11usize
            },
            u16_u32_u16x2_resolve_with => {
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                let c = read_u16_ptr(p, 7);
                let d = read_u16_ptr(p, 9);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                write_instr_u16(out, 12, c);
                write_instr_u16(out, 14, d);
                $max_reg = $max_reg.max((a as i32).max(regs_max_reg(c, d)));
                $max_str = $max_str.max(b as i64);
                11usize
            },
            get_prop => {
                $check_wide;
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u32_ptr(p, 5);
                let d = read_u32_ptr(p, 9);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u32(out, 8, c);
                write_instr_u32(out, 12, d);
                $max_reg = $max_reg.max(a.max(b) as i32);
                $max_str = $max_str.max(c as i64);
                $max_ic = $max_ic.max(d as i64);
                13usize
            },
            set_prop => {
                $check_wide;
                let a = read_u16_ptr(p, 1);
                let b = read_u32_ptr(p, 3);
                let c = read_u16_ptr(p, 7);
                let d = read_u32_ptr(p, 9);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u32(out, 8, b);
                write_instr_u16(out, 12, c);
                write_instr_u32(out, 16, d);
                $max_reg = $max_reg.max(a.max(c) as i32);
                $max_str = $max_str.max(b as i64);
                $max_ic = $max_ic.max(d as i64);
                13usize
            },
            call_method => {
                $check_wide;
                let a = read_u16_ptr(p, 1);
                let b = read_u16_ptr(p, 3);
                let c = read_u32_ptr(p, 5);
                let d = read_u16_ptr(p, 9);
                let e = read_u16_ptr(p, 11);
                let f = read_u32_ptr(p, 13);
                write_instr_tag(out, op);
                write_instr_u16(out, 4, a);
                write_instr_u16(out, 6, b);
                write_instr_u32(out, 8, c);
                write_instr_u16(out, 12, d);
                write_instr_u16(out, 14, e);
                write_instr_u32(out, 16, f);
                $max_reg = $max_reg.max((a.max(b) as i32).max(args_max_reg(d, e)));
                $max_str = $max_str.max(c as i64);
                $max_ic = $max_ic.max(f as i64);
                17usize
            },
            rare => {
                $check_wide;
                let buf = &*p.cast::<[u8; MAX_INSTR_BYTES]>();
                let mut rare_bounds = RareBounds::new();
                let len = decode_rare_instr_into::<true>(op, buf, dst, &mut rare_bounds).get();
                $max_reg = $max_reg.max(rare_bounds.max_reg);
                $max_str = $max_str.max(rare_bounds.max_str);
                $max_const = $max_const.max(rare_bounds.max_const);
                len
            },
            invalid => {
                let $invalid_op = op;
                $on_invalid
            },
        )
    }};
}

/// Decodes one instruction from `buf` directly into `dst`, returning its non-zero encoded byte
/// length (`1..=MAX_INSTR_BYTES`) or `None` if `buf[0]` is an unknown opcode.
///
/// # Safety
/// `dst` must be valid for writes.
#[inline(always)]
unsafe fn decode_instr_into<const VALIDATE: bool>(
    buf: &[u8; MAX_INSTR_BYTES],
    dst: *mut Instr,
    bounds: &mut CodeBounds,
    fn_idx: u32,
    deferred: &mut DeferredProtos,
) -> Option<NonZeroUsize> {
    // SAFETY: `buf` provides `MAX_INSTR_BYTES` readable bytes, `dst` is valid for writes,
    // compile-time assertions verify every opcode's tag and RFC-2195 payload offsets, and every
    // valid arm produces a non-zero length in `1..=MAX_INSTR_BYTES`.
    unsafe {
        let len = if VALIDATE {
            decode_instr_validate_step!(
                buf.as_ptr(),
                dst,
                fn_idx => fn_idx,
                deferred => deferred,
                max_reg => bounds.max_reg,
                max_cell => bounds.max_cell,
                max_upval => bounds.max_upval,
                max_str => bounds.max_str,
                max_pc => bounds.max_pc,
                max_const => bounds.max_const,
                max_ic => bounds.max_ic,
                max_proto => bounds.max_proto,
                max_site => bounds.max_site,
                check_wide => {},
                on_invalid => |_op| return None,
            )
        } else {
            decode_instr_step!(
                buf.as_ptr(),
                dst,
                check_wide => {},
                on_invalid => |_op| return None,
            )
        };
        Some(NonZeroUsize::new_unchecked(len))
    }
}

#[inline(never)]
fn decode_code_validated<const VALIDATE: bool>(
    cur: &mut Reader<'_>,
    code_len: usize,
    fn_idx: u32,
    deferred: &mut DeferredProtos,
) -> Result<(Vec<Instr>, CodeBounds), DecodeErr> {
    if cur.rest.len() < code_len {
        return Err(DecodeErr::Eof);
    }
    if code_len == 0 {
        return Ok((Vec::new(), CodeBounds::new()));
    }
    const { assert!(!std::mem::needs_drop::<Instr>()) };
    let mut code = Vec::<Instr>::with_capacity(code_len);
    let start = cur.rest.as_ptr();
    let mut p = start;
    // SAFETY: `cur.rest.len()` bytes starting at `start` are within one allocation.
    let end = unsafe { start.add(cur.rest.len()) };
    let mut dst = code.as_mut_ptr();
    // SAFETY: `code` has capacity >= `code_len`.
    let dst_end = unsafe { dst.add(code_len) };

    let mut max_reg: i32 = -1;
    let mut max_cell: i32 = -1;
    let mut max_upval: i32 = -1;
    let mut max_str: i64 = -1;
    let mut max_pc: i64 = -1;
    let mut max_const: i64 = -1;
    let mut max_ic: i64 = -1;
    let mut max_proto: i64 = -1;
    let mut max_site: i64 = -1;

    if cur.rest.len() >= FAST_TAIL_MARGIN {
        // SAFETY: `cur.rest.len() >= FAST_TAIL_MARGIN`, so `end.sub(FAST_TAIL_MARGIN) >= start`.
        let fast_end = unsafe { end.sub(FAST_TAIL_MARGIN) };
        while dst < dst_end && p <= fast_end {
            // SAFETY: `p <= end - FAST_TAIL_MARGIN` guarantees `FAST_TAIL_MARGIN` (`11`) readable
            // bytes for all `<= 11`-byte shapes, the four `> 11`-byte shapes check
            // `(end as usize - p as usize) < MAX_INSTR_BYTES` before reading beyond 11 bytes,
            // and `dst < dst_end` points into `code`'s spare capacity.
            let len = unsafe {
                if VALIDATE {
                    decode_instr_validate_step!(
                        p,
                        dst,
                        fn_idx => fn_idx,
                        deferred => deferred,
                        max_reg => max_reg,
                        max_cell => max_cell,
                        max_upval => max_upval,
                        max_str => max_str,
                        max_pc => max_pc,
                        max_const => max_const,
                        max_ic => max_ic,
                        max_proto => max_proto,
                        max_site => max_site,
                        check_wide => {
                            if (end as usize - p as usize) < MAX_INSTR_BYTES {
                                cold_path();
                                break;
                            }
                        },
                        on_invalid => |op| {
                            cold_path();
                            return Err(DecodeErr::UnknownOpcode(op));
                        },
                    )
                } else {
                    decode_instr_step!(
                        p,
                        dst,
                        check_wide => {
                            if (end as usize - p as usize) < MAX_INSTR_BYTES {
                                cold_path();
                                break;
                            }
                        },
                        on_invalid => |op| {
                            cold_path();
                            return Err(DecodeErr::UnknownOpcode(op));
                        },
                    )
                }
            };
            // SAFETY: `len <= FAST_TAIL_MARGIN` for normal shapes (`p <= end - FAST_TAIL_MARGIN`)
            // and `len <= MAX_INSTR_BYTES` for wide shapes (which checked
            // `end - p >= MAX_INSTR_BYTES`), so `p.add(len) <= end`.
            p = unsafe { p.add(len) };
            // SAFETY: `dst < dst_end`, so `dst.add(1) <= dst_end`.
            dst = unsafe { dst.add(1) };
        }
    }

    let mut bounds = CodeBounds {
        max_reg,
        max_cell,
        max_upval,
        max_str,
        max_pc,
        max_const,
        max_ic,
        max_proto,
        max_site,
    };

    // SAFETY: `p` is within `start..=end`.
    let consumed = unsafe { p.offset_from(start) as usize };
    // SAFETY: `consumed <= cur.rest.len()`.
    cur.rest = unsafe { cur.rest.get_unchecked(consumed..) };

    if dst < dst_end {
        // SAFETY: `dst..dst_end` lies within `code`'s allocated spare capacity, and exiting the
        // fast loop guarantees `cur.rest.len() < MAX_INSTR_BYTES`.
        unsafe {
            decode_instr_tail_loop::<VALIDATE>(
                &mut cur.rest,
                dst,
                dst_end,
                &mut bounds,
                fn_idx,
                deferred,
            )?;
        }
    }
    // SAFETY: All `code_len` elements were initialized above and `Instr: Copy`.
    unsafe {
        code.set_len(code_len);
    }
    Ok((code, bounds))
}

#[cfg(test)]
fn decode_code(cur: &mut Reader<'_>, code_len: usize) -> Result<Vec<Instr>, DecodeErr> {
    let mut deferred = DeferredProtos::new();
    decode_code_validated::<false>(cur, code_len, 0, &mut deferred).map(|(code, _)| code)
}

/// Decodes the remaining tail instructions (`rest.len() < MAX_INSTR_BYTES`) into `dst..dst_end`.
///
/// # Safety
/// `dst..dst_end` must be valid for writes and `dst <= dst_end`.
#[cold]
#[inline(never)]
unsafe fn decode_instr_tail_loop<const VALIDATE: bool>(
    rest: &mut &[u8],
    mut dst: *mut Instr,
    dst_end: *mut Instr,
    bounds: &mut CodeBounds,
    fn_idx: u32,
    deferred: &mut DeferredProtos,
) -> Result<(), DecodeErr> {
    let rem = rest.len();
    if rem == 0 {
        return Err(DecodeErr::Eof);
    }
    debug_assert!(rem < MAX_INSTR_BYTES);
    // `rem <= MAX_INSTR_BYTES - 1 = 16`, so any `off < rem` satisfies `off <= 15`
    // and `off + MAX_INSTR_BYTES <= 32 == TAIL_BUF_LEN`.
    const TAIL_BUF_LEN: usize = MAX_INSTR_BYTES * 2 - 2;
    let mut tmp = [0u8; TAIL_BUF_LEN];
    // Copy `1..=16` bytes without calling `memcpy` so this stays a leaf function.
    // SAFETY: Each branch only accesses `0..rem` in `rest` and `tmp`, with `1 <= rem <= 16`.
    unsafe {
        let src = rest.as_ptr();
        let out = tmp.as_mut_ptr();
        if rem >= 8 {
            let lo = src.cast::<u64>().read_unaligned();
            let hi = src.add(rem - 8).cast::<u64>().read_unaligned();
            out.cast::<u64>().write_unaligned(lo);
            out.add(rem - 8).cast::<u64>().write_unaligned(hi);
        } else if rem >= 4 {
            let lo = src.cast::<u32>().read_unaligned();
            let hi = src.add(rem - 4).cast::<u32>().read_unaligned();
            out.cast::<u32>().write_unaligned(lo);
            out.add(rem - 4).cast::<u32>().write_unaligned(hi);
        } else {
            out.write(src.read());
            if rem >= 2 {
                out.add(1).write(src.add(1).read());
                if rem == 3 {
                    out.add(2).write(src.add(2).read());
                }
            }
        }
    }

    let mut off = 0usize;
    while dst < dst_end {
        if off >= rem {
            return Err(DecodeErr::Eof);
        }
        // SAFETY: `off < rem <= MAX_INSTR_BYTES - 1`, so `off + MAX_INSTR_BYTES <= TAIL_BUF_LEN`.
        let buf = unsafe { &*tmp.as_ptr().add(off).cast::<[u8; MAX_INSTR_BYTES]>() };
        // SAFETY: Caller guarantees `dst..dst_end` is valid for writes.
        let Some(len) =
            (unsafe { decode_instr_into::<VALIDATE>(buf, dst, bounds, fn_idx, deferred) })
        else {
            return Err(DecodeErr::UnknownOpcode(buf[0]));
        };
        off += len.get();
        if off > rem {
            return Err(DecodeErr::Eof);
        }
        // SAFETY: `dst < dst_end`, so `dst.add(1) <= dst_end`.
        dst = unsafe { dst.add(1) };
    }
    // SAFETY: `off <= rem == rest.len()`.
    *rest = unsafe { rest.get_unchecked(off..) };
    Ok(())
}

#[cfg(test)]
fn decode_instr_tail(cur: &mut Reader<'_>) -> Result<Instr, DecodeErr> {
    let mut slot = MaybeUninit::<Instr>::uninit();
    let dst = slot.as_mut_ptr();
    let mut bounds = CodeBounds::new();
    let mut deferred = DeferredProtos::new();
    // SAFETY: `dst..dst.add(1)` points to `slot`.
    unsafe {
        if cur.rest.len() >= MAX_INSTR_BYTES {
            let buf = &*cur.rest.as_ptr().cast::<[u8; MAX_INSTR_BYTES]>();
            let Some(len) = decode_instr_into::<false>(buf, dst, &mut bounds, 0, &mut deferred)
            else {
                return Err(DecodeErr::UnknownOpcode(buf[0]));
            };
            cur.rest = cur.rest.get_unchecked(len.get()..);
        } else {
            decode_instr_tail_loop::<false>(
                &mut cur.rest,
                dst,
                dst.add(1),
                &mut bounds,
                0,
                &mut deferred,
            )?;
        }
        Ok(slot.assume_init())
    }
}

/// Commits initialized elements into a pre-allocated `Vec<T>` on drop so decoding loops can
/// write directly into spare capacity and track progress in a register while staying drop-safe
/// on early `Err` returns or unwinds.
struct InitGuard<'a, T> {
    vec: &'a mut Vec<T>,
    len: usize,
}

impl<'a, T> InitGuard<'a, T> {
    #[inline(always)]
    fn new(vec: &'a mut Vec<T>) -> Self {
        let len = vec.len();
        Self { vec, len }
    }

    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut T {
        // SAFETY: `self.len == self.vec.len() <= self.vec.capacity()` on construction, and
        // callers only advance `self.len` up to `self.vec.capacity()`.
        unsafe { self.vec.as_mut_ptr().add(self.len) }
    }
}

impl<T> Drop for InitGuard<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: Callers only increment `self.len` after initializing each slot in
        // `0..self.len` within `self.vec.capacity()`.
        unsafe {
            self.vec.set_len(self.len);
        }
    }
}

#[inline(always)]
fn decode_table<const STRIDE: usize, T>(
    cur: &mut Reader<'_>,
    decode: impl FnMut(&[u8; STRIDE]) -> T,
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
        // SAFETY: Caller pre-allocated `max_encoded_len(module) + BUF_SLACK_BYTES` bytes.
        unsafe {
            self.ptr.add(off).write(v);
        }
    }

    #[inline(always)]
    fn write_u16_at(&mut self, off: usize, v: u16) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= (off + 2) as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module) + BUF_SLACK_BYTES` bytes.
        unsafe {
            self.ptr.add(off).cast::<u16>().write_unaligned(v.to_le());
        }
    }

    #[inline(always)]
    fn write_u32_at(&mut self, off: usize, v: u32) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= (off + 4) as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module) + BUF_SLACK_BYTES` bytes.
        unsafe {
            self.ptr.add(off).cast::<u32>().write_unaligned(v.to_le());
        }
    }

    #[inline(always)]
    fn write_u64_at(&mut self, off: usize, v: u64) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= (off + 8) as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module) + BUF_SLACK_BYTES` bytes, so
        // packed writes that overshoot `advance(len)` by at most `BUF_SLACK_BYTES` stay in bounds.
        unsafe {
            self.ptr.add(off).cast::<u64>().write_unaligned(v.to_le());
        }
    }

    #[inline(always)]
    fn advance(&mut self, n: usize) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= n as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module) + BUF_SLACK_BYTES` bytes.
        unsafe {
            self.ptr = self.ptr.add(n);
        }
    }

    #[inline(always)]
    fn write_packed_u64(&mut self, word: u64, len: usize) {
        self.write_u64_at(0, word);
        self.advance(len);
    }

    #[inline(always)]
    fn write_u8(&mut self, v: u8) {
        self.write_u8_at(0, v);
        self.advance(1);
    }

    #[inline(always)]
    fn write_bytes(&mut self, bytes: &[u8]) {
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= bytes.len() as isize);
        // SAFETY: Caller pre-allocated `max_encoded_len(module) + BUF_SLACK_BYTES` bytes,
        // which includes `module.source.len()` bytes for the source text.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, bytes.len());
        }
        self.advance(bytes.len());
    }

    #[inline(always)]
    fn write_strings(&mut self, strings: &[String]) {
        self.write_u32(strings.len() as u32);
        // SAFETY: Caller pre-allocated `max_encoded_len(module) + BUF_SLACK_BYTES` bytes,
        // which includes `4 + s.len()` for every string in `strings`.
        self.ptr = unsafe { encode_string_pool(self.ptr, strings) };
        #[cfg(debug_assertions)]
        debug_assert!(unsafe { self.end.offset_from(self.ptr) } >= 0);
    }

    #[inline(always)]
    fn write_u32(&mut self, v: u32) {
        self.write_u32_at(0, v);
        self.advance(4);
    }

    #[inline(always)]
    fn write_op_u32(&mut self, op: u8, a: u32) {
        self.write_packed_u64((op as u64) | ((a as u64) << 8), 5);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeErr {
    Eof,
    InvalidMagic,
    UnsupportedVersion(u32),
    InvalidUtf8,
    InvalidUtf16Literal,
    InvalidSourceRange,
    UnknownConstTag(u8),
    UnknownOpcode(u8),
    Invalid(&'static str),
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
            Self::InvalidUtf16Literal => "invalid UTF-16 literal in .sjec constant pool".to_owned(),
            Self::InvalidSourceRange => "invalid function source range in .sjec".to_owned(),
            Self::InvalidUtf8 => "invalid UTF-8 in .sjec string pool".to_owned(),
            Self::UnknownConstTag(tag) => format!("unknown constant tag {tag}"),
            Self::UnknownOpcode(op) => format!("unknown instruction opcode {op}"),
            Self::Invalid(reason) => format!("invalid .sjec module: {reason}"),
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
    use crate::{compile_module_source, compile_source};

    /// Structural decode without the cross-table validation of the public `decode_module`: the
    /// wire-format tests below build modules with arbitrary operands.
    fn decode_module(bytes: &[u8]) -> Result<CompiledModule, String> {
        decode_module_inner::<false>(bytes).map_err(DecodeErr::into_string)
    }

    fn assert_module_roundtrip(module: &CompiledModule) {
        let encoded = encode_module(module);
        let decoded = decode_module(&encoded).unwrap();
        let reencoded = encode_module(&decoded);
        assert_eq!(encoded, reencoded);
        assert_eq!(decoded.source, module.source);
        assert_eq!(decoded.strings, module.strings);
        assert_eq!(decoded.constants, module.constants);
        assert_eq!(decoded.template_sites, module.template_sites);
        assert_eq!(decoded.module_deps, module.module_deps);
        assert_eq!(decoded.module_record, module.module_record);
        assert_eq!(decoded.functions.len(), module.functions.len());
        for (dec, orig) in decoded.functions.iter().zip(&module.functions) {
            assert_eq!(dec.source, orig.source);
            assert_eq!(dec.name_str, orig.name_str);
            assert_eq!(dec.arity, orig.arity);
            assert_eq!(dec.length, orig.length);
            assert_eq!(dec.has_rest, orig.has_rest);
            assert_eq!(dec.is_arrow, orig.is_arrow);
            assert_eq!(dec.is_generator, orig.is_generator);
            assert_eq!(dec.is_async, orig.is_async);
            assert_eq!(dec.uses_arguments, orig.uses_arguments);
            assert_eq!(dec.mapped_arguments, orig.mapped_arguments);
            assert_eq!(dec.strict, orig.strict);
            assert_eq!(dec.is_method, orig.is_method);
            assert_eq!(dec.is_class_constructor, orig.is_class_constructor);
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
            length: 1,
            has_rest: true,
            is_arrow: false,
            is_generator: true,
            is_async: true,
            is_method: true,
            is_class_constructor: true,
            uses_arguments: true,
            mapped_arguments: false,
            strict: true,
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
            source: Default::default(),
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
            Instr::ForInHas {
                state: 1,
                obj: 2,
                key: 3,
                idx: 4,
            },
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
            Instr::GetSuperBase { dst: 1 },
            Instr::GetSuperRef {
                dst: 1,
                base: 2,
                key: 3,
            },
            Instr::SetSuperRef {
                base: 1,
                key: 2,
                val: 3,
                strict: 1,
            },
            Instr::ThrowReferenceError { msg: 803 },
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
            Instr::EnterWith { obj: 1 },
            Instr::GetWithBinding {
                dst: 1,
                obj: 2,
                name: 806,
            },
            Instr::CoerceThis,
            Instr::SetWithBinding {
                obj: 1,
                name: 808,
                src: 2,
            },
            Instr::ResolveWith {
                dst: 1,
                name: 807,
                objs: 2,
                count: 3,
            },
            Instr::Dispose {
                reg: 1,
                is_async: true,
            },
            Instr::ThrowTypeError { msg: 808 },
            Instr::LoadEmpty { dst: 1 },
            Instr::CheckTdz { src: 2, name: 809 },
            Instr::DeclareGlobals { decls: 810 },
            Instr::DeleteGlobal { dst: 1, name: 811 },
            Instr::InitGlobal { name: 812, src: 1 },
            Instr::CallWithThis {
                dst: 1,
                callee: 2,
                this_reg: 3,
                args_start: 4,
                argc: 5,
            },
            Instr::DirectEval {
                dst: 1,
                callee: 2,
                args_start: 3,
                argc: 4,
                ctx: 0x0102_0304,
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
                is_defer: true,
            },
            Instr::DynamicImport {
                dst: 1,
                spec: 2,
                opts: 3,
            },
            Instr::DynamicImportSource {
                dst: 1,
                spec: 2,
                opts: 3,
            },
            Instr::DynamicImportDefer {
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
            Instr::ToElemKey { obj: 3, key: 4 },
            Instr::ConstructSpread {
                dst: 1,
                callee: 2,
                args_arr: 3,
            },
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
            Instr::SetFunctionName {
                func: 1,
                key: 2,
                prefix: 1,
            },
            Instr::DefineMethod {
                obj: 1,
                key: 2,
                func: 3,
                kind: 2,
            },
            Instr::NewDecoratorContext {
                dst: 1,
                name: 2,
                inits: 3,
                kind: 0x101,
            },
            Instr::RunInitializers {
                list: 1,
                this_reg: 2,
                val: 3,
                chain: 1,
            },
            Instr::CloseDecoratorContext { ctx: 4 },
            Instr::ObjectRest {
                dst: 1,
                src: 2,
                excluded: 3,
            },
        ]
    }

    fn encode_single_instr(instr: Instr) -> Vec<u8> {
        let mut raw = [MaybeUninit::<u8>::uninit(); MAX_INSTR_BYTES + BUF_SLACK_BYTES];
        let len = {
            let mut w = BufWriter::new(&mut raw);
            encode_instr(&mut w, &instr);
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
            source: Default::default(),
            module_record: Default::default(),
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
                    is_defer: false,
                },
                ModuleDep {
                    spec: 2,
                    is_json: true,
                    is_defer: true,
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
            source: Default::default(),
            module_record: Default::default(),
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

        let instr = Instr::ForInHas {
            state: 1,
            obj: 2,
            key: 3,
            idx: 4,
        };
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

        let instr = Instr::ConstructSpread {
            dst: 1,
            callee: 2,
            args_arr: 3,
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

        let instr = Instr::EnterWith { obj: 1 };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::GetWithBinding {
            dst: 1,
            obj: 2,
            name: 806,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::CoerceThis;
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::SetWithBinding {
            obj: 1,
            name: 808,
            src: 2,
        };
        let res = decode_tail(instr);
        assert_eq!(res, (Ok(instr), 0, Err(DecodeErr::Eof)));

        let instr = Instr::ResolveWith {
            dst: 1,
            name: 807,
            objs: 2,
            count: 3,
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
            is_defer: false,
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
            decode_module_inner::<false>(bytes).map(|_| ()),
            decode_module(bytes).is_err(),
        )
    }

    fn empty_tables_function(code: Vec<Instr>) -> FunctionProto {
        FunctionProto {
            name_str: 0,
            arity: 1,
            length: 1,
            has_rest: false,
            is_arrow: true,
            is_generator: false,
            is_async: false,
            is_method: false,
            is_class_constructor: false,
            uses_arguments: false,
            mapped_arguments: false,
            strict: false,
            num_regs: 4,
            num_local_cells: 0,
            captured_params: Vec::new(),
            upvalues: Vec::new(),
            ic_count: 2,
            handlers: Vec::new(),
            return_handlers: Vec::new(),
            source: Default::default(),
            code,
        }
    }

    fn empty_metadata_function(code: Vec<Instr>) -> FunctionProto {
        FunctionProto {
            name_str: 0x1122_3344,
            arity: 0x5566,
            length: 0x0ff0,
            has_rest: true,
            is_arrow: true,
            is_generator: false,
            is_async: true,
            is_method: false,
            is_class_constructor: false,
            uses_arguments: true,
            mapped_arguments: false,
            strict: false,
            num_regs: 0x7788,
            num_local_cells: 0x99aa,
            captured_params: vec![],
            upvalues: vec![],
            ic_count: 0xbbcc_ddee,
            handlers: vec![],
            return_handlers: vec![],
            source: Default::default(),
            code,
        }
    }

    fn decode_func_with_trailing(func: &FunctionProto, trailing: &[u8]) -> (FunctionProto, usize) {
        let mut bytes = encode_single_function(func);
        bytes.extend_from_slice(trailing);
        let mut cur = Reader { rest: &bytes };
        let decoded = decode_function(&mut cur).unwrap();
        (decoded, cur.rest.len())
    }

    fn encode_instrs(instrs: &[Instr]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &instr in instrs {
            bytes.extend_from_slice(&encode_single_instr(instr));
        }
        bytes
    }

    fn assert_truncations_eof(prefix_instrs: &[Instr], target: Instr) {
        let mut prefix_bytes = encode_instrs(prefix_instrs);
        let target_bytes = encode_single_instr(target);
        let code_len = (prefix_instrs.len() + 1) as u32;
        for cut in 0..target_bytes.len() {
            prefix_bytes.truncate(encode_instrs(prefix_instrs).len());
            prefix_bytes.extend_from_slice(&target_bytes[..cut]);
            let bytes = module_with_single_function_code(code_len, &prefix_bytes);
            assert_eq!(decode_rejection(&bytes), (Err(DecodeErr::Eof), true));
        }
    }

    fn module_with_function(func: FunctionProto) -> CompiledModule {
        CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: vec![],
            constants: vec![],
            functions: vec![func],
            template_sites: vec![],
            module_deps: vec![],
        }
    }

    #[test]
    fn decode_tail_boundaries_and_metadata_tables() {
        let short_func = empty_tables_function(vec![
            Instr::Nop,
            Instr::LoadUndef { dst: 1 },
            Instr::Return { val: 1 },
        ]);
        for trailing_len in 0..=17 {
            let trailing = vec![0xA5u8; trailing_len];
            let (dec, rem) = decode_func_with_trailing(&short_func, &trailing);
            assert_eq!((dec.code, rem), (short_func.code.clone(), trailing_len));
        }

        let mut long_code = vec![
            Instr::LoadConst { dst: 0, idx: 1 },
            Instr::LoadInt { dst: 1, imm: 42 },
            Instr::Add {
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            Instr::GetProp {
                dst: 3,
                obj: 2,
                key: 5,
                ic: 0,
            },
            Instr::Call {
                dst: 4,
                callee: 3,
                args_start: 0,
                argc: 2,
            },
        ];
        long_code.extend_from_slice(&[
            Instr::Move { dst: 5, src: 4 },
            Instr::Inc { reg: 5 },
            Instr::Return { val: 5 },
        ]);
        let long_func = empty_tables_function(long_code);
        for trailing_len in 0..=17 {
            let trailing = vec![0u8; trailing_len];
            let (dec, rem) = decode_func_with_trailing(&long_func, &trailing);
            assert_eq!((dec.code, rem), (long_func.code.clone(), trailing_len));
        }

        let empty_module = CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: Vec::new(),
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        };
        assert_module_roundtrip(&empty_module);

        let ascii_and_utf8_module = CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: vec![
                String::new(),
                "a".to_owned(),
                "seven77".to_owned(),
                "eight888".to_owned(),
                "sixteen_bytes_16".to_owned(),
                "a".repeat(70),
                "日本語テスト".to_owned(),
                "prefix-café-🚀".to_owned(),
            ],
            constants: vec![ConstValue::Int(7), ConstValue::Str(5)],
            functions: vec![empty_tables_function(Vec::new()), short_func.clone()],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        };
        assert_module_roundtrip(&ascii_and_utf8_module);

        let mut only_captured = empty_tables_function(vec![Instr::Return { val: 0 }]);
        only_captured.captured_params = vec![(0, 1)];
        assert_module_roundtrip(&CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: vec![only_captured],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        });

        let mut only_upvalues = empty_tables_function(vec![Instr::Return { val: 0 }]);
        only_upvalues.upvalues = vec![UpvalueDesc {
            is_local: false,
            index: 3,
        }];
        assert_module_roundtrip(&CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: vec![only_upvalues],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        });

        let mut only_handlers = empty_tables_function(vec![Instr::Return { val: 0 }]);
        only_handlers.handlers = vec![ExceptionHandler {
            try_start: 0,
            try_end: 1,
            catch_pc: 1,
            catch_reg: 2,
        }];
        assert_module_roundtrip(&CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: vec![only_handlers],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        });

        let mut only_return_handlers = empty_tables_function(vec![Instr::Return { val: 0 }]);
        only_return_handlers.return_handlers = vec![ReturnHandler {
            try_start: 0,
            try_end: 1,
            handler_pc: 1,
            ret_reg: 2,
        }];
        assert_module_roundtrip(&CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: vec![only_return_handlers],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        });

        assert_module_roundtrip(&CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: vec!["a".to_owned()],
            constants: Vec::new(),
            functions: vec![short_func.clone()],
            template_sites: vec![(vec![0], vec![0])],
            module_deps: Vec::new(),
        });

        assert_module_roundtrip(&CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: vec!["./dep.js".to_owned()],
            constants: Vec::new(),
            functions: vec![short_func],
            template_sites: Vec::new(),
            module_deps: vec![ModuleDep {
                spec: 0,
                is_json: true,
                is_defer: false,
            }],
        });
    }

    #[test]
    fn packed_encoding_payload_sizes_and_metadata() {
        // Verify exact little-endian wire bytes and round-trip across all instruction payload sizes.
        let b1 = encode_single_instr(Instr::Nop);
        assert_eq!(b1, vec![73]);

        let b3 = encode_single_instr(Instr::LoadUndef { dst: 0x1234 });
        assert_eq!(b3, vec![2, 0x34, 0x12]);

        let b4 = encode_single_instr(Instr::Dispose {
            reg: 0x1234,
            is_async: true,
        });
        assert_eq!(b4, vec![95, 0x34, 0x12, 1]);

        let b5_u32 = encode_single_instr(Instr::Jump {
            target: 0x1234_5678,
        });
        assert_eq!(b5_u32, vec![45, 0x78, 0x56, 0x34, 0x12]);

        let b5_u16x2 = encode_single_instr(Instr::Move {
            dst: 0x1234,
            src: 0x5678,
        });
        assert_eq!(b5_u16x2, vec![7, 0x34, 0x12, 0x78, 0x56]);

        let b6 = encode_single_instr(Instr::GetIterator {
            dst: 0x1234,
            src: 0x5678,
            is_async: true,
        });
        assert_eq!(b6, vec![98, 0x34, 0x12, 0x78, 0x56, 1]);

        let b7_u16x3 = encode_single_instr(Instr::Add {
            dst: 0x1234,
            lhs: 0x5678,
            rhs: 0x9abc,
        });
        assert_eq!(b7_u16x3, vec![14, 0x34, 0x12, 0x78, 0x56, 0xbc, 0x9a]);

        let b7_u16_u32 = encode_single_instr(Instr::LoadConst {
            dst: 0x1234,
            idx: 0x5678_9abc,
        });
        assert_eq!(b7_u16_u32, vec![0, 0x34, 0x12, 0xbc, 0x9a, 0x78, 0x56]);

        let b7_u32_u16 = encode_single_instr(Instr::SetGlobal {
            name: 0x1234_5678,
            src: 0x9abc,
        });
        assert_eq!(b7_u32_u16, vec![9, 0x78, 0x56, 0x34, 0x12, 0xbc, 0x9a]);

        let b8_acc = encode_single_instr(Instr::DefineAccessor {
            obj: 0x1234,
            key: 0x5678,
            func: 0x9abc,
            is_setter: true,
        });
        assert_eq!(b8_acc, vec![74, 0x34, 0x12, 0x78, 0x56, 0xbc, 0x9a, 1]);

        let b8_imp = encode_single_instr(Instr::ImportModule {
            dst: 0x1234,
            spec: 0x5678_9abc,
            is_json: true,
            is_defer: false,
        });
        assert_eq!(b8_imp, vec![104, 0x34, 0x12, 0xbc, 0x9a, 0x78, 0x56, 1]);

        let b9_cmp = encode_single_instr(Instr::LtJumpFalse {
            lhs: 0x1234,
            rhs: 0x5678,
            target: 0x9abc_def0,
        });
        assert_eq!(
            b9_cmp,
            vec![50, 0x34, 0x12, 0x78, 0x56, 0xf0, 0xde, 0xbc, 0x9a]
        );

        let b9_call = encode_single_instr(Instr::Call {
            dst: 0x1234,
            callee: 0x5678,
            args_start: 0x9abc,
            argc: 0xdef0,
        });
        assert_eq!(
            b9_call,
            vec![66, 0x34, 0x12, 0x78, 0x56, 0xbc, 0x9a, 0xf0, 0xde]
        );

        let b9_prop = encode_single_instr(Instr::DefineOwnProp {
            obj: 0x1234,
            key: 0x5678_9abc,
            val: 0xdef0,
        });
        assert_eq!(
            b9_prop,
            vec![110, 0x34, 0x12, 0xbc, 0x9a, 0x78, 0x56, 0xf0, 0xde]
        );

        let b10 = encode_single_instr(Instr::Dispose {
            reg: 0x1234,
            is_async: true,
        });
        assert_eq!(b10, vec![95, 0x34, 0x12, 1]);

        let b11_known = encode_single_instr(Instr::CallKnown {
            dst: 0x1234,
            proto_id: 0x5678_9abc,
            args_start: 0xdef0,
            argc: 0x1357,
        });
        assert_eq!(
            b11_known,
            vec![
                68, 0x34, 0x12, 0xbc, 0x9a, 0x78, 0x56, 0xf0, 0xde, 0x57, 0x13
            ]
        );

        let b11_getp = encode_single_instr(Instr::GetPrivate {
            dst: 0x1234,
            obj: 0x5678,
            brand: 0x9abc,
            slot_id: 0xdef0_1357,
        });
        assert_eq!(
            b11_getp,
            vec![
                88, 0x34, 0x12, 0x78, 0x56, 0xbc, 0x9a, 0x57, 0x13, 0xf0, 0xde
            ]
        );

        let b11_setp = encode_single_instr(Instr::SetPrivate {
            obj: 0x1234,
            brand: 0x5678,
            slot_id: 0x9abc_def0,
            val: 0x1357,
        });
        assert_eq!(
            b11_setp,
            vec![
                89, 0x34, 0x12, 0x78, 0x56, 0xf0, 0xde, 0xbc, 0x9a, 0x57, 0x13
            ]
        );

        let b11_cwt = encode_single_instr(Instr::CallWithThis {
            dst: 0x1234,
            callee: 0x5678,
            this_reg: 0x9abc,
            args_start: 0xdef0,
            argc: 0x1357,
        });
        assert_eq!(
            b11_cwt,
            vec![
                97, 0x34, 0x12, 0x78, 0x56, 0xbc, 0x9a, 0xf0, 0xde, 0x57, 0x13
            ]
        );

        let b11_re = encode_single_instr(Instr::NewRegExp {
            dst: 0x1234,
            pattern: 0x5678_9abc,
            flags: 0xdef0_1357,
        });
        assert_eq!(
            b11_re,
            vec![
                103, 0x34, 0x12, 0xbc, 0x9a, 0x78, 0x56, 0x57, 0x13, 0xf0, 0xde
            ]
        );

        let b11_reexp = encode_single_instr(Instr::ReexportBinding {
            name: 0x1234_5678,
            ns: 0x9abc,
            src_name: 0xdef0_1357,
        });
        assert_eq!(
            b11_reexp,
            vec![
                109, 0x78, 0x56, 0x34, 0x12, 0xbc, 0x9a, 0x57, 0x13, 0xf0, 0xde
            ]
        );

        let b12 = encode_single_instr(Instr::DefinePrivate {
            obj: 0x1234,
            brand: 0x5678,
            slot_id: 0x9abc_def0,
            val: 0x1357,
            kind: 0x02,
        });
        assert_eq!(
            b12,
            vec![
                87, 0x34, 0x12, 0x78, 0x56, 0xf0, 0xde, 0xbc, 0x9a, 0x57, 0x13, 2
            ]
        );

        let b13_get = encode_single_instr(Instr::GetProp {
            dst: 0x1234,
            obj: 0x5678,
            key: 0x9abc_def0,
            ic: 0x1357_9bdf,
        });
        assert_eq!(
            b13_get,
            vec![
                58, 0x34, 0x12, 0x78, 0x56, 0xf0, 0xde, 0xbc, 0x9a, 0xdf, 0x9b, 0x57, 0x13
            ]
        );

        let b13_set = encode_single_instr(Instr::SetProp {
            obj: 0x1234,
            key: 0x5678_9abc,
            val: 0xdef0,
            ic: 0x1357_9bdf,
        });
        assert_eq!(
            b13_set,
            vec![
                59, 0x34, 0x12, 0xbc, 0x9a, 0x78, 0x56, 0xf0, 0xde, 0xdf, 0x9b, 0x57, 0x13
            ]
        );

        let b17 = encode_single_instr(Instr::CallMethod {
            dst: 0x1234,
            obj: 0x5678,
            key: 0x9abc_def0,
            args_start: 0x1357,
            argc: 0x9bdf,
            ic: 0x2468_ace0,
        });
        assert_eq!(
            b17,
            vec![
                67, 0x34, 0x12, 0x78, 0x56, 0xf0, 0xde, 0xbc, 0x9a, 0x57, 0x13, 0xdf, 0x9b, 0xe0,
                0xac, 0x68, 0x24
            ]
        );

        // Round-trip module with all-empty metadata fast paths and every payload size.
        let payload_code = vec![
            Instr::Nop,
            Instr::LoadUndef { dst: 0x1234 },
            Instr::Dispose {
                reg: 0x1234,
                is_async: true,
            },
            Instr::Move {
                dst: 0x1234,
                src: 0x5678,
            },
            Instr::GetIterator {
                dst: 0x1234,
                src: 0x5678,
                is_async: true,
            },
            Instr::Add {
                dst: 0x1234,
                lhs: 0x5678,
                rhs: 0x9abc,
            },
            Instr::DefineAccessor {
                obj: 0x1234,
                key: 0x5678,
                func: 0x9abc,
                is_setter: true,
            },
            Instr::Call {
                dst: 0x1234,
                callee: 0x5678,
                args_start: 0x9abc,
                argc: 0xdef0,
            },
            Instr::Dispose {
                reg: 0x1234,
                is_async: true,
            },
            Instr::CallKnown {
                dst: 0x1234,
                proto_id: 0x5678_9abc,
                args_start: 0xdef0,
                argc: 0x1357,
            },
            Instr::DefinePrivate {
                obj: 0x1234,
                brand: 0x5678,
                slot_id: 0x9abc_def0,
                val: 0x1357,
                kind: 2,
            },
            Instr::GetProp {
                dst: 0x1234,
                obj: 0x5678,
                key: 0x9abc_def0,
                ic: 0x1357_9bdf,
            },
            Instr::SetProp {
                obj: 0x1234,
                key: 0x5678_9abc,
                val: 0xdef0,
                ic: 0x1357_9bdf,
            },
            Instr::CallMethod {
                dst: 0x1234,
                obj: 0x5678,
                key: 0x9abc_def0,
                args_start: 0x1357,
                argc: 0x9bdf,
                ic: 0x2468_ace0,
            },
        ];
        assert_module_roundtrip(&module_with_function(empty_metadata_function(
            payload_code.clone(),
        )));

        // Verify exact 21B header + 16B zero metadata tables + 4B code_len for an empty function.
        let empty_fn_bytes = encode_single_function(&empty_metadata_function(vec![]));
        assert_eq!(
            empty_fn_bytes,
            vec![
                0x44, 0x33, 0x22, 0x11, // name_str
                0x66, 0x55, // arity
                1, 1, 0, 1, 1, // flags
                0x88, 0x77, // num_regs
                0xaa, 0x99, // num_local_cells
                0xee, 0xdd, 0xcc, 0xbb, // ic_count
                0xf0, 0x0f, // length
                0, 0, 0, 0, // captured_params
                0, 0, 0, 0, // upvalues
                0, 0, 0, 0, // handlers
                0, 0, 0, 0, // return_handlers
                0, 0, 0, 0, // code
            ]
        );

        // Verify each individual metadata table disables the empty fast path.
        let mut with_captured = empty_metadata_function(vec![Instr::Nop]);
        with_captured.captured_params = vec![(0x1122, 0x3344)];
        assert_module_roundtrip(&module_with_function(with_captured));

        let mut with_upvalues = empty_metadata_function(vec![Instr::Nop]);
        with_upvalues.upvalues = vec![UpvalueDesc {
            is_local: true,
            index: 0x5566,
        }];
        assert_module_roundtrip(&module_with_function(with_upvalues));

        let mut with_handlers = empty_metadata_function(vec![Instr::Nop]);
        with_handlers.handlers = vec![ExceptionHandler {
            try_start: 1,
            try_end: 2,
            catch_pc: 3,
            catch_reg: 0x7788,
        }];
        assert_module_roundtrip(&module_with_function(with_handlers));

        let mut with_ret_handlers = empty_metadata_function(vec![Instr::Nop]);
        with_ret_handlers.return_handlers = vec![ReturnHandler {
            try_start: 4,
            try_end: 5,
            handler_pc: 6,
            ret_reg: 0x99aa,
        }];
        assert_module_roundtrip(&module_with_function(with_ret_handlers));

        // Verify module-level template_sites / module_deps combinations and non-empty metadata.
        let mut with_templates_only = module_with_function(minimal_function(payload_code.clone()));
        with_templates_only.template_sites = vec![(vec![1, 2], vec![3, 4])];
        assert_module_roundtrip(&with_templates_only);

        let mut with_deps_only = module_with_function(minimal_function(payload_code.clone()));
        with_deps_only.module_deps = vec![ModuleDep {
            spec: 0x1234_5678,
            is_json: true,
            is_defer: false,
        }];
        assert_module_roundtrip(&with_deps_only);

        let mut with_local_exports_only =
            module_with_function(minimal_function(payload_code.clone()));
        with_local_exports_only.module_record.local_exports = vec![ModuleLocalExport {
            export_name: 1,
            local_name: 2,
        }];
        assert_module_roundtrip(&with_local_exports_only);

        let mut with_record = with_deps_only.clone();
        with_record.module_record = ModuleRecord {
            imports: vec![ModuleImportEntry {
                request: 0x1234_5678,
                import_name: crate::ir::MODULE_NAME_ALL,
            }],
            local_exports: vec![ModuleLocalExport {
                export_name: 3,
                local_name: 4,
            }],
            indirect_exports: vec![ModuleIndirectExport {
                export_name: 5,
                request: 0x1234_5678,
                import_name: 6,
            }],
            star_exports: vec![0x1234_5678],
            has_top_level_await: false,
        };
        assert_module_roundtrip(&with_record);

        let mut with_tla_only = with_deps_only.clone();
        with_tla_only.module_record.has_top_level_await = true;
        assert_module_roundtrip(&with_tla_only);

        with_record.module_record.has_top_level_await = true;
        assert_module_roundtrip(&with_record);
    }

    #[test]
    fn roundtrips_function_source() {
        let module = compile_source("function f(a) { return 'é'; }\nf(1);", "t.js").unwrap();
        assert_eq!(module.source, "function f(a) { return 'é'; }\nf(1);");
        assert_module_roundtrip(&module);
        let decoded = decode_module(&encode_module(&module)).unwrap();
        let range = decoded.functions[1].source;
        let text = &decoded.source[range.start as usize..range.end as usize];
        assert_eq!(text, "function f(a) { return 'é'; }");
    }

    #[test]
    fn rejects_invalid_source_ranges() {
        fn with_range(start: u32, end: u32) -> Vec<u8> {
            let mut module = module_with_strings(Vec::new());
            module.source = "é".to_owned();
            module.functions[0].source = SourceRange { start, end };
            encode_module(&module)
        }

        let res = decode_rejection(&with_range(0, 2));
        assert_eq!(res, (Ok(()), false));

        let res = decode_rejection(&with_range(0, 1));
        assert_eq!(res, (Err(DecodeErr::InvalidSourceRange), true));

        let res = decode_rejection(&with_range(0, 3));
        assert_eq!(res, (Err(DecodeErr::InvalidSourceRange), true));
    }

    #[test]
    fn rejects_corrupt_and_truncated_inputs() {
        let res = decode_rejection(b"XXXX\x01\x00\x00\x00");
        assert_eq!(res, (Err(DecodeErr::InvalidMagic), true));

        let res = decode_rejection(b"XXXX\x01");
        assert_eq!(res, (Err(DecodeErr::InvalidMagic), true));

        let res = decode_rejection(b"SJEC\x07\x00\x00\x00");
        assert_eq!(res, (Err(DecodeErr::UnsupportedVersion(7)), true));

        let res = decode_rejection(b"SJE");
        assert_eq!(res, (Err(DecodeErr::Eof), true));

        let res = decode_rejection(b"SJEC\x01\x00");
        assert_eq!(res, (Err(DecodeErr::Eof), true));

        // Invalid UTF-8 in string pool (short, ASCII-prefixed, truncated, overlong, and >64B)
        let res = decode_rejection(&module_with_string_bytes(&[0xff, 0xfe]));
        assert_eq!(res, (Err(DecodeErr::InvalidUtf8), true));

        let res = decode_rejection(&module_with_string_bytes(b"hello\x80"));
        assert_eq!(res, (Err(DecodeErr::InvalidUtf8), true));

        let res = decode_rejection(&module_with_string_bytes(&[0xe2, 0x82]));
        assert_eq!(res, (Err(DecodeErr::InvalidUtf8), true));

        let res = decode_rejection(&module_with_string_bytes(&[0xc0, 0xaf]));
        assert_eq!(res, (Err(DecodeErr::InvalidUtf8), true));

        let mut long_bad_utf8 = vec![b'a'; 72];
        long_bad_utf8.push(0xff);
        let res = decode_rejection(&module_with_string_bytes(&long_bad_utf8));
        assert_eq!(res, (Err(DecodeErr::InvalidUtf8), true));

        // Unknown constant tag (tail path and fast path)
        let res = decode_rejection(&module_with_const_tag(99));
        assert_eq!(res, (Err(DecodeErr::UnknownConstTag(99)), true));

        let mut fast_bad_const = module_with_const_tag(8);
        fast_bad_const.extend_from_slice(&[0u8; 16]);
        let res = decode_rejection(&fast_bad_const);
        assert_eq!(res, (Err(DecodeErr::UnknownConstTag(8)), true));

        // Huge corrupt code_len must return EOF without OOMing
        let res = decode_rejection(&module_with_single_function_code(u32::MAX, &[]));
        assert_eq!(res, (Err(DecodeErr::Eof), true));

        // Unknown opcodes in tail (<8B, 8..16B), fast path (>=17B), and mid-stream
        let res = decode_rejection(&module_with_single_function_code(1, &[123]));
        assert_eq!(res, (Err(DecodeErr::UnknownOpcode(123)), true));

        let res = decode_rejection(&module_with_single_function_code(1, &[254]));
        assert_eq!(res, (Err(DecodeErr::UnknownOpcode(254)), true));

        let res = decode_rejection(&module_with_single_function_code(
            1,
            &[124, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ));
        assert_eq!(res, (Err(DecodeErr::UnknownOpcode(124)), true));

        let res = decode_rejection(&module_with_single_function_code(1, &[255; 20]));
        assert_eq!(res, (Err(DecodeErr::UnknownOpcode(255)), true));

        let mut mid_bad_op = encode_instrs(&[
            Instr::LoadConst { dst: 0, idx: 0 },
            Instr::LoadInt { dst: 1, imm: 1 },
            Instr::Add {
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
        ]);
        mid_bad_op.push(201);
        mid_bad_op.extend_from_slice(&[0u8; 8]);
        let res = decode_rejection(&module_with_single_function_code(4, &mid_bad_op));
        assert_eq!(res, (Err(DecodeErr::UnknownOpcode(201)), true));

        // Truncated instructions at every distinct encoded length (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17)
        let prefix = [
            Instr::LoadConst { dst: 0, idx: 1 },
            Instr::LoadInt { dst: 1, imm: 2 },
            Instr::Add {
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
        ];
        assert_truncations_eof(&[], Instr::Nop);
        assert_truncations_eof(&prefix, Instr::Nop);

        assert_truncations_eof(&[], Instr::Return { val: 1 });
        assert_truncations_eof(&prefix, Instr::Return { val: 1 });

        assert_truncations_eof(
            &[],
            Instr::Dispose {
                reg: 1,
                is_async: false,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::Dispose {
                reg: 1,
                is_async: false,
            },
        );

        assert_truncations_eof(&[], Instr::Move { dst: 1, src: 2 });
        assert_truncations_eof(&prefix, Instr::Move { dst: 1, src: 2 });

        assert_truncations_eof(
            &[],
            Instr::GetIterator {
                dst: 1,
                src: 2,
                is_async: true,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::GetIterator {
                dst: 1,
                src: 2,
                is_async: true,
            },
        );

        assert_truncations_eof(&[], Instr::LoadConst { dst: 1, idx: 2 });
        assert_truncations_eof(&prefix, Instr::LoadConst { dst: 1, idx: 2 });

        assert_truncations_eof(
            &[],
            Instr::ImportModule {
                dst: 1,
                spec: 2,
                is_json: true,
                is_defer: false,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::ImportModule {
                dst: 1,
                spec: 2,
                is_json: true,
                is_defer: false,
            },
        );

        assert_truncations_eof(
            &[],
            Instr::Call {
                dst: 1,
                callee: 2,
                args_start: 3,
                argc: 4,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::Call {
                dst: 1,
                callee: 2,
                args_start: 3,
                argc: 4,
            },
        );

        assert_truncations_eof(
            &[],
            Instr::Dispose {
                reg: 1,
                is_async: true,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::Dispose {
                reg: 1,
                is_async: true,
            },
        );

        assert_truncations_eof(
            &[],
            Instr::CallKnown {
                dst: 1,
                proto_id: 2,
                args_start: 3,
                argc: 4,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::CallKnown {
                dst: 1,
                proto_id: 2,
                args_start: 3,
                argc: 4,
            },
        );

        assert_truncations_eof(
            &[],
            Instr::DefinePrivate {
                obj: 1,
                brand: 2,
                slot_id: 3,
                val: 4,
                kind: 1,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::DefinePrivate {
                obj: 1,
                brand: 2,
                slot_id: 3,
                val: 4,
                kind: 1,
            },
        );

        assert_truncations_eof(
            &[],
            Instr::GetProp {
                dst: 1,
                obj: 2,
                key: 3,
                ic: 4,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::GetProp {
                dst: 1,
                obj: 2,
                key: 3,
                ic: 4,
            },
        );

        assert_truncations_eof(
            &[],
            Instr::CallMethod {
                dst: 1,
                obj: 2,
                key: 3,
                args_start: 4,
                argc: 5,
                ic: 6,
            },
        );
        assert_truncations_eof(
            &prefix,
            Instr::CallMethod {
                dst: 1,
                obj: 2,
                key: 3,
                args_start: 4,
                argc: 5,
                ic: 6,
            },
        );

        // Truncated trailing template_sites + module_deps (4 zero bytes instead of 8)
        let mut trunc_trailing = module_with_single_function_code(0, &[]);
        trunc_trailing.extend_from_slice(&0u32.to_le_bytes());
        let res = decode_rejection(&trunc_trailing);
        assert_eq!(res, (Err(DecodeErr::Eof), true));

        // Every prefix truncation of a valid module returns Err without panicking
        let valid = encode_module(
            &compile_source("function f(x) { return x + 1; }\nf(2);", "t.js").unwrap(),
        );
        for cut in 0..valid.len() {
            assert_eq!(decode_rejection(&valid[..cut]), (Err(DecodeErr::Eof), true));
        }
    }

    fn compiled_script(source: &str) -> CompiledModule {
        compile_source(source, "t.js").unwrap()
    }

    fn encoded_module(source: &str) -> Vec<u8> {
        encode_module(&compile_module_source(source, "t.mjs").unwrap())
    }

    fn assert_strict_prefixes_eof(bytes: &[u8]) {
        for cut in 0..bytes.len() {
            assert_eq!(decode_rejection(&bytes[..cut]), (Err(DecodeErr::Eof), true));
        }
    }

    const OPERAND_SOURCE: &str = "x = 'a' + 1.5;";

    /// Inserts `instr` at the start of the entry function, which keeps the code ending with a
    /// terminator and every other operand in range.
    fn rejects_instr(source: &str, instr: Instr) -> bool {
        let mut module = compiled_script(source);
        module.functions[0].code.insert(0, instr);
        super::decode_module(&encode_module(&module)).is_err()
    }

    #[test]
    fn module_record_truncation() {
        let exports = encoded_module("export const a = 1;");
        assert_strict_prefixes_eof(&exports);
        let record = super::decode_module(&exports).unwrap().module_record;
        assert_eq!(record.local_exports.len(), 1);

        let tla = encoded_module("await 1;");
        assert_strict_prefixes_eof(&tla);
        assert!(
            super::decode_module(&tla)
                .unwrap()
                .module_record
                .has_top_level_await
        );

        let both = encoded_module("export const a = await 1;");
        assert_strict_prefixes_eof(&both);
        let record = super::decode_module(&both).unwrap().module_record;
        assert!(record.has_top_level_await && record.local_exports.len() == 1);

        let empty = encoded_module("const a = 1;");
        assert_strict_prefixes_eof(&empty);
        assert!(
            super::decode_module(&empty)
                .unwrap()
                .module_record
                .is_empty()
        );
    }

    #[test]
    fn validates_constants_and_tables() {
        let mut module = compiled_script("1;");
        module.constants.push(ConstValue::Str(99));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.constants.push(ConstValue::BigInt(99));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.strings.push("not digits".to_owned());
        module
            .constants
            .push(ConstValue::BigInt(module.strings.len() as u32 - 1));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.template_sites.push((vec![99], vec![99]));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.functions.clear();
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.functions[0].name_str = 99;
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compile_module_source("export const a = 1;", "t.mjs").unwrap();
        module.module_record.local_exports[0].local_name = 99;
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compile_module_source("export const a = 1;", "t.mjs").unwrap();
        module.module_deps.push(ModuleDep {
            spec: 99,
            is_json: false,
            is_defer: false,
        });
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.strings.push(String::new());
        module
            .constants
            .push(ConstValue::BigInt(module.strings.len() as u32 - 1));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.strings.push("abcd".to_owned());
        module
            .constants
            .push(ConstValue::Utf16(module.strings.len() as u32 - 1));
        assert!(super::decode_module(&encode_module(&module)).is_ok());

        let mut module = compiled_script("1;");
        module.strings.push("abc".to_owned());
        module
            .constants
            .push(ConstValue::Utf16(module.strings.len() as u32 - 1));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.constants.push(ConstValue::Utf16(99));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compile_module_source("export const a = 1;", "t.mjs").unwrap();
        module.module_record.imports.push(ModuleImportEntry {
            request: 0,
            import_name: MODULE_NAME_ALL,
        });
        module.module_record.imports.push(ModuleImportEntry {
            request: 0,
            import_name: MODULE_NAME_DEFERRED,
        });
        assert!(super::decode_module(&encode_module(&module)).is_ok());

        module.module_record.imports.push(ModuleImportEntry {
            request: 0,
            import_name: 99,
        });
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compile_module_source("export const a = 1;", "t.mjs").unwrap();
        module
            .module_record
            .indirect_exports
            .push(ModuleIndirectExport {
                export_name: 0,
                request: 0,
                import_name: MODULE_NAME_DEFERRED,
            });
        assert!(super::decode_module(&encode_module(&module)).is_ok());

        module
            .module_record
            .indirect_exports
            .push(ModuleIndirectExport {
                export_name: 0,
                request: 99,
                import_name: MODULE_NAME_ALL,
            });
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compile_module_source("export const a = 1;", "t.mjs").unwrap();
        module.module_record.star_exports.push(99);
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.source = "abc".to_owned();
        module.functions[0].source = SourceRange { start: 0, end: 3 };
        assert!(super::decode_module(&encode_module(&module)).is_ok());

        module.functions[0].source = SourceRange { start: 5, end: 3 };
        assert!(super::decode_module(&encode_module(&module)).is_ok());

        module.functions[0].source = SourceRange { start: 0, end: 4 };
        assert!(super::decode_module(&encode_module(&module)).is_err());
    }

    #[test]
    fn validates_instruction_operands() {
        let valid = Instr::LoadConst { dst: 0, idx: 0 };
        assert!(!rejects_instr(OPERAND_SOURCE, valid));

        let valid = Instr::GetGlobal { dst: 0, name: 0 };
        assert!(!rejects_instr(OPERAND_SOURCE, valid));

        let valid = Instr::Jump { target: 0 };
        assert!(!rejects_instr(OPERAND_SOURCE, valid));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::LoadConst { dst: 0, idx: 99 }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::LoadInt {
                dst: u16::MAX,
                imm: 1
            }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::GetGlobal { dst: 0, name: 99 }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::MakeClosure {
                dst: 0,
                proto_id: 99
            }
        ));

        assert!(rejects_instr(OPERAND_SOURCE, Instr::Jump { target: 99 }));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::GetTemplateObject {
                dst: 0,
                site_id: 99
            }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::GetLocalCell { dst: 0, slot: 99 }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::GetUpval { dst: 0, idx: 99 }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::GetProp {
                dst: 0,
                obj: 0,
                key: 0,
                ic: 99
            }
        ));

        let call = Instr::Call {
            dst: 0,
            callee: 0,
            args_start: u16::MAX - 1,
            argc: 3,
        };
        assert!(rejects_instr(OPERAND_SOURCE, call));

        let spread_call = Instr::Call {
            dst: 0,
            callee: 0,
            args_start: 0,
            argc: u16::MAX,
        };
        assert!(!rejects_instr(OPERAND_SOURCE, spread_call));

        let bad_spread_call = Instr::Call {
            dst: 0,
            callee: 0,
            args_start: u16::MAX,
            argc: u16::MAX,
        };
        assert!(rejects_instr(OPERAND_SOURCE, bad_spread_call));

        let num_regs = compiled_script(OPERAND_SOURCE).functions[0].num_regs;
        assert!(!rejects_instr(
            OPERAND_SOURCE,
            Instr::SuperCallFrom {
                dst: 0,
                func: num_regs - 2,
                args_start: 0,
                argc: u16::MAX,
            }
        ));
        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::SuperCallFrom {
                dst: 0,
                func: num_regs - 1,
                args_start: 0,
                argc: 0,
            }
        ));

        assert!(!rejects_instr(
            OPERAND_SOURCE,
            Instr::DynamicImport {
                dst: 0,
                spec: 0,
                opts: u16::MAX,
            }
        ));

        assert!(!rejects_instr(
            OPERAND_SOURCE,
            Instr::DynamicImportSource {
                dst: 0,
                spec: 0,
                opts: u16::MAX,
            }
        ));

        assert!(!rejects_instr(
            OPERAND_SOURCE,
            Instr::DynamicImportDefer {
                dst: 0,
                spec: 0,
                opts: u16::MAX,
            }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::DynamicImport {
                dst: 0,
                spec: 0,
                opts: num_regs,
            }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::DynamicImportSource {
                dst: 0,
                spec: 0,
                opts: num_regs,
            }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::DynamicImportDefer {
                dst: 0,
                spec: 0,
                opts: num_regs,
            }
        ));

        assert!(!rejects_instr(
            OPERAND_SOURCE,
            Instr::ReexportBinding {
                name: 0,
                ns: 0,
                src_name: MODULE_NAME_ALL,
            }
        ));
        assert!(!rejects_instr(
            OPERAND_SOURCE,
            Instr::ReexportBinding {
                name: 0,
                ns: 0,
                src_name: MODULE_NAME_DEFERRED,
            }
        ));
        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::ReexportBinding {
                name: 0,
                ns: 0,
                src_name: 99,
            }
        ));
        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::ReexportBinding {
                name: 99,
                ns: 0,
                src_name: MODULE_NAME_ALL,
            }
        ));

        assert!(!rejects_instr(
            OPERAND_SOURCE,
            Instr::NewRegExpUtf16 {
                dst: 0,
                pattern: 0,
                flags: 0,
            }
        ));
        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::NewRegExpUtf16 {
                dst: 0,
                pattern: 99,
                flags: 0,
            }
        ));
        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::NewRegExpUtf16 {
                dst: 0,
                pattern: 0,
                flags: 99,
            }
        ));

        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::DirectEval {
                dst: 0,
                callee: 0,
                args_start: 0,
                argc: 0,
                ctx: 99,
            }
        ));
        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::CallWithThis {
                dst: 0,
                callee: 0,
                this_reg: num_regs,
                args_start: 0,
                argc: 0,
            }
        ));
        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::ResolveWith {
                dst: 0,
                name: 0,
                objs: num_regs,
                count: 1,
            }
        ));
        assert!(rejects_instr(
            OPERAND_SOURCE,
            Instr::GetTemplateObject {
                dst: 0,
                site_id: u32::MAX,
            }
        ));

        // Zero-register function with a valid Jump terminator vs invalid Return operand.
        let mut zero_reg = compiled_script("1;");
        zero_reg.functions[0].num_regs = 0;
        zero_reg.functions[0].code = vec![Instr::Jump { target: 0 }];
        assert!(super::decode_module(&encode_module(&zero_reg)).is_ok());

        zero_reg.functions[0].code = vec![Instr::Return { val: 0 }];
        assert!(super::decode_module(&encode_module(&zero_reg)).is_err());

        // Cross-function upvalue validation (including spilling past the inline deferred cap).
        let mut closure_mod =
            compiled_script("function f() { let x = 1; return () => x; }\nf()();");
        assert!(super::decode_module(&encode_module(&closure_mod)).is_ok());

        for _ in 0..40 {
            closure_mod.functions[1].code.insert(
                0,
                Instr::MakeClosure {
                    dst: 0,
                    proto_id: 2,
                },
            );
        }
        assert!(super::decode_module(&encode_module(&closure_mod)).is_ok());

        closure_mod.functions[2].upvalues[0] = UpvalueDesc {
            is_local: true,
            index: 99,
        };
        assert!(super::decode_module(&encode_module(&closure_mod)).is_err());

        closure_mod.functions[2].upvalues[0] = UpvalueDesc {
            is_local: false,
            index: 0,
        };
        assert!(super::decode_module(&encode_module(&closure_mod)).is_err());
    }

    #[test]
    fn validates_decorator_instruction_operands() {
        let valid = Instr::NewDecoratorContext {
            dst: 0,
            name: 0,
            inits: 0,
            kind: 1,
        };
        assert!(!rejects_instr(OPERAND_SOURCE, valid));

        let invalid = Instr::NewDecoratorContext {
            dst: 0,
            name: u16::MAX,
            inits: 0,
            kind: 1,
        };
        assert!(rejects_instr(OPERAND_SOURCE, invalid));

        let valid = Instr::RunInitializers {
            list: 0,
            this_reg: 0,
            val: 0,
            chain: 1,
        };
        assert!(!rejects_instr(OPERAND_SOURCE, valid));

        let invalid = Instr::RunInitializers {
            list: 0,
            this_reg: 0,
            val: u16::MAX,
            chain: 0,
        };
        assert!(rejects_instr(OPERAND_SOURCE, invalid));
    }

    #[test]
    fn validates_function_metadata() {
        let mut module = compiled_script("1;");
        module.functions[0].handlers.push(ExceptionHandler {
            try_start: 0,
            try_end: 1,
            catch_pc: 99,
            catch_reg: 0,
        });
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.functions[0].handlers.push(ExceptionHandler {
            try_start: 1,
            try_end: 0,
            catch_pc: 0,
            catch_reg: 0,
        });
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.functions[0].return_handlers.push(ReturnHandler {
            try_start: 0,
            try_end: 99,
            handler_pc: 0,
            ret_reg: 0,
        });
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.functions[0].captured_params.push((0, 0));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.functions[0].num_local_cells = 1;
        module.functions[0].captured_params.push((99, 0));
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.functions[0].code.push(Instr::Nop);
        assert!(super::decode_module(&encode_module(&module)).is_err());

        let mut module = compiled_script("1;");
        module.functions[0].code.clear();
        assert!(super::decode_module(&encode_module(&module)).is_err());
    }

    #[test]
    fn accepts_compiled_modules() {
        let source = "function f(a) { let n = 0; try { n += a; } catch (e) { n = 1; } return () => n; }\nf(1)();";
        assert!(super::decode_module(&encode_module(&compiled_script(source))).is_ok());

        let source =
            "class A { #x = 1; static m() { return `a${1}b`; } }\nfunction* g() { yield 1; }\n10n;";
        assert!(super::decode_module(&encode_module(&compiled_script(source))).is_ok());

        let source =
            "import a from 'a'; export { b } from 'b'; export * from 'c'; export default a;";
        assert!(super::decode_module(&encoded_module(source)).is_ok());
    }

    fn module_with_strings(strings: Vec<String>) -> CompiledModule {
        CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings,
            constants: vec![ConstValue::Int(42), ConstValue::Str(0)],
            functions: vec![empty_tables_function(vec![Instr::Return { val: 0 }])],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        }
    }

    fn module_with_raw_string_pool(count: u32, entries: &[&[u8]]) -> Vec<u8> {
        let mut bytes = module_header_prefix();
        bytes.extend_from_slice(&count.to_le_bytes());
        for entry in entries {
            bytes.extend_from_slice(&(entry.len() as u32).to_le_bytes());
            bytes.extend_from_slice(entry);
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes
    }

    fn module_with_bad_byte_at(len: usize, bad_pos: usize) -> Vec<u8> {
        let mut raw = vec![b'a'; len];
        raw[bad_pos] = 0x80;
        module_with_raw_string_pool(1, &[&raw])
    }

    #[test]
    fn string_pool_roundtrip_and_boundaries() {
        let empty_pool = module_with_strings(Vec::new());
        assert_module_roundtrip(&empty_pool);

        // ASCII lengths 0..=20 (covers empty, 1, 2..=3, 4..=7, 8..=16, and >16 long fallback)
        for len in 0..=20 {
            let s: String = (0..len)
                .map(|i| char::from(b'a' + (i as u8 % 26)))
                .collect();
            let module = module_with_strings(vec![s]);
            assert_module_roundtrip(&module);
        }

        // Multi-byte UTF-8 across every byte length 2..=20, with non-ASCII at start and end
        for len in 2..=20 {
            let prefix_non_ascii = format!("é{}", "x".repeat(len - 2));
            assert_eq!(prefix_non_ascii.len(), len);
            assert_module_roundtrip(&module_with_strings(vec![prefix_non_ascii]));

            let suffix_non_ascii = format!("{}é", "x".repeat(len - 2));
            assert_eq!(suffix_non_ascii.len(), len);
            assert_module_roundtrip(&module_with_strings(vec![suffix_non_ascii]));
        }

        let multi_byte_pool = module_with_strings(vec![
            String::new(),
            "a".to_owned(),
            "é".to_owned(),
            "€".to_owned(),
            "😀".to_owned(),
            "a€b".to_owned(),
            "é€😀".to_owned(),
            "ab😀cd".to_owned(),
            "한글테스트".to_owned(),
            "0123456789abcdef".to_owned(),
            "0123456789abcdefg".to_owned(),
            "short_after_long".to_owned(),
            "x".to_owned(),
            "😀😀😀😀😀".to_owned(),
            "tail".to_owned(),
        ]);
        assert_module_roundtrip(&multi_byte_pool);

        // Long string first forces immediate transition into `encode_string_pool_long`
        let long_first_pool = module_with_strings(vec![
            "0123456789abcdef_long".to_owned(),
            String::new(),
            "a".to_owned(),
            "bc".to_owned(),
            "defg".to_owned(),
            "hijklmno".to_owned(),
            "é€😀".to_owned(),
        ]);
        assert_module_roundtrip(&long_first_pool);
    }

    #[test]
    fn string_pool_rejects_invalid_and_truncated_inputs() {
        // Invalid UTF-8 byte at every position across all short-string length buckets (1..=16) and >16
        for len in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 20] {
            for pos in [0, len / 2, len - 1] {
                let res = decode_rejection(&module_with_bad_byte_at(len, pos));
                assert_eq!(res, (Err(DecodeErr::InvalidUtf8), true));
            }
        }

        // Mid-pool invalid UTF-8 after valid short ASCII and UTF-8 strings (tests drop safety)
        let mid_bad_short = module_with_raw_string_pool(3, &[b"ok", "é€".as_bytes(), b"abc\xff"]);
        assert_eq!(
            decode_rejection(&mid_bad_short),
            (Err(DecodeErr::InvalidUtf8), true)
        );

        let mid_bad_long =
            module_with_raw_string_pool(3, &[b"ok", "😀".as_bytes(), b"0123456789abcdef\xfeextra"]);
        assert_eq!(
            decode_rejection(&mid_bad_long),
            (Err(DecodeErr::InvalidUtf8), true)
        );

        // Corrupt huge str_count must return EOF without OOMing
        let mut huge_count = module_header_prefix();
        huge_count.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_rejection(&huge_count), (Err(DecodeErr::Eof), true));

        // Truncated str_count header
        let mut trunc_count = module_header_prefix();
        trunc_count.extend_from_slice(&[1, 0]);
        assert_eq!(decode_rejection(&trunc_count), (Err(DecodeErr::Eof), true));

        // Mid-pool truncated length prefix (< 4 bytes left for entry 2)
        let mut mid_trunc_len = module_header_prefix();
        mid_trunc_len.extend_from_slice(&3u32.to_le_bytes());
        mid_trunc_len.extend_from_slice(&2u32.to_le_bytes());
        mid_trunc_len.extend_from_slice(b"hi");
        mid_trunc_len.extend_from_slice(&4u32.to_le_bytes());
        mid_trunc_len.extend_from_slice("😀".as_bytes());
        mid_trunc_len.extend_from_slice(&[5, 0]);
        assert_eq!(
            decode_rejection(&mid_trunc_len),
            (Err(DecodeErr::Eof), true)
        );

        // Mid-pool truncated string payload (declared length exceeds remaining bytes)
        let mut mid_trunc_payload = module_header_prefix();
        mid_trunc_payload.extend_from_slice(&2u32.to_le_bytes());
        mid_trunc_payload.extend_from_slice(&5u32.to_le_bytes());
        mid_trunc_payload.extend_from_slice(b"hello");
        mid_trunc_payload.extend_from_slice(&12u32.to_le_bytes());
        mid_trunc_payload.extend_from_slice(b"short");
        assert_eq!(
            decode_rejection(&mid_trunc_payload),
            (Err(DecodeErr::Eof), true)
        );

        // Mid-pool huge u32::MAX string length must return EOF without OOMing
        let mut mid_huge_len = module_header_prefix();
        mid_huge_len.extend_from_slice(&2u32.to_le_bytes());
        mid_huge_len.extend_from_slice(&4u32.to_le_bytes());
        mid_huge_len.extend_from_slice(b"good");
        mid_huge_len.extend_from_slice(&u32::MAX.to_le_bytes());
        mid_huge_len.extend_from_slice(b"abcd");
        assert_eq!(decode_rejection(&mid_huge_len), (Err(DecodeErr::Eof), true));
    }

    #[test]
    fn init_guard_commits_and_drops_safely() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        struct Tracked {
            id: usize,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for Tracked {
            fn drop(&mut self) {
                assert!(self.id < 100);
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let mut full = Vec::<Tracked>::with_capacity(4);
        {
            let mut guard = InitGuard::new(&mut full);
            let mut dst = guard.as_mut_ptr();
            while guard.len < 4 {
                unsafe {
                    dst.write(Tracked {
                        id: guard.len,
                        drops: Arc::clone(&drops),
                    });
                    guard.len += 1;
                    dst = dst.add(1);
                }
            }
        }
        assert_eq!(full.len(), 4);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        drop(full);
        assert_eq!(drops.load(Ordering::Relaxed), 4);

        let drops = Arc::new(AtomicUsize::new(0));
        let partial_err: Result<Vec<Tracked>, ()> = (|| {
            let mut vec = Vec::<Tracked>::with_capacity(5);
            let mut guard = InitGuard::new(&mut vec);
            let mut dst = guard.as_mut_ptr();
            while guard.len < 5 {
                if guard.len == 2 {
                    return Err(());
                }
                unsafe {
                    dst.write(Tracked {
                        id: guard.len,
                        drops: Arc::clone(&drops),
                    });
                    guard.len += 1;
                    dst = dst.add(1);
                }
            }
            drop(guard);
            Ok(vec)
        })();
        assert!(partial_err.is_err());
        assert_eq!(drops.load(Ordering::Relaxed), 2);

        let drops = Arc::new(AtomicUsize::new(0));
        let drops_unwind = Arc::clone(&drops);
        let unwind_res = std::panic::catch_unwind(move || {
            let mut vec = Vec::<Tracked>::with_capacity(6);
            let mut guard = InitGuard::new(&mut vec);
            let mut dst = guard.as_mut_ptr();
            while guard.len < 6 {
                assert!(guard.len < 3, "simulated mid-loop panic");
                unsafe {
                    dst.write(Tracked {
                        id: guard.len,
                        drops: Arc::clone(&drops_unwind),
                    });
                    guard.len += 1;
                    dst = dst.add(1);
                }
            }
        });
        assert!(unwind_res.is_err());
        assert_eq!(drops.load(Ordering::Relaxed), 3);
    }

    fn module_with_raw_functions(fn_count: u32, fn_bytes: &[u8]) -> Vec<u8> {
        let mut bytes = module_header_prefix();
        bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 string
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(b"foo");
        bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 constant
        bytes.push(4); // Null
        bytes.extend_from_slice(&fn_count.to_le_bytes());
        bytes.extend_from_slice(fn_bytes);
        bytes
    }

    #[test]
    fn mid_function_list_truncation_and_errors() {
        let fn0 = minimal_function(vec![
            Instr::LoadConst { dst: 0, idx: 0 },
            Instr::Return { val: 0 },
        ]);
        let fn1 = empty_tables_function(vec![
            Instr::LoadInt { dst: 0, imm: 7 },
            Instr::Return { val: 0 },
        ]);
        let fn2 = minimal_function(vec![
            Instr::Add {
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            Instr::Return { val: 2 },
        ]);
        let fn0_bytes = encode_single_function(&fn0);
        let fn1_bytes = encode_single_function(&fn1);
        let fn2_bytes = encode_single_function(&fn2);

        let mut prefix_two_fns = Vec::new();
        prefix_two_fns.extend_from_slice(&fn0_bytes);
        prefix_two_fns.extend_from_slice(&fn1_bytes);

        // Truncated inside fn2 header after two valid functions (drops fn0 and fn1 via InitGuard)
        let mut trunc_hdr = prefix_two_fns.clone();
        trunc_hdr.extend_from_slice(&fn2_bytes[..10]);
        assert_eq!(
            decode_rejection(&module_with_raw_functions(3, &trunc_hdr)),
            (Err(DecodeErr::Eof), true)
        );

        // Truncated inside fn2 metadata tables after two valid functions
        let mut trunc_tables = prefix_two_fns.clone();
        trunc_tables.extend_from_slice(&fn2_bytes[..FUNC_HEADER_BYTES + 6]);
        assert_eq!(
            decode_rejection(&module_with_raw_functions(3, &trunc_tables)),
            (Err(DecodeErr::Eof), true)
        );

        // Truncated inside fn2 bytecode stream after two valid functions
        let mut trunc_code = prefix_two_fns.clone();
        trunc_code.extend_from_slice(&fn2_bytes[..fn2_bytes.len() - 1]);
        assert_eq!(
            decode_rejection(&module_with_raw_functions(3, &trunc_code)),
            (Err(DecodeErr::Eof), true)
        );

        // Unknown opcode inside fn2 tail path and fast path (>= 17 trailing bytes)
        let mut bad_op_tail = prefix_two_fns.clone();
        bad_op_tail.extend_from_slice(&[0u8; FUNC_HEADER_BYTES]);
        bad_op_tail.extend_from_slice(&[0u8; 16]);
        bad_op_tail.extend_from_slice(&1u32.to_le_bytes());
        bad_op_tail.push(222);
        assert_eq!(
            decode_rejection(&module_with_raw_functions(3, &bad_op_tail)),
            (Err(DecodeErr::UnknownOpcode(222)), true)
        );

        let mut bad_op_fast = bad_op_tail;
        bad_op_fast.extend_from_slice(&[0u8; 24]);
        assert_eq!(
            decode_rejection(&module_with_raw_functions(3, &bad_op_fast)),
            (Err(DecodeErr::UnknownOpcode(222)), true)
        );

        // Corrupt huge fn_count must return EOF without OOMing
        assert_eq!(
            decode_rejection(&module_with_raw_functions(u32::MAX, &fn0_bytes)),
            (Err(DecodeErr::Eof), true)
        );

        // Every prefix truncation of a rich multi-function module returns EOF cleanly
        let rich = CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: vec![
                "a".to_owned(),
                "short_ident".to_owned(),
                "0123456789abcdef_long".to_owned(),
                "한글".to_owned(),
            ],
            constants: vec![
                ConstValue::Int(1),
                ConstValue::Float(2.5),
                ConstValue::Str(1),
                ConstValue::Bool(true),
            ],
            functions: vec![fn0, fn1, fn2],
            template_sites: vec![(vec![0, 1], vec![2, 3])],
            module_deps: vec![ModuleDep {
                spec: 1,
                is_json: true,
                is_defer: false,
            }],
        };
        let encoded = encode_module(&rich);
        for cut in 0..encoded.len() {
            assert_eq!(
                decode_rejection(&encoded[..cut]),
                (Err(DecodeErr::Eof), true)
            );
        }
    }

    #[test]
    fn normalizes_non_canonical_bools_and_widened_shapes() {
        // Non-0/1 bool bytes across constants, function header flags, upvalues, rare instructions,
        // and module_deps must decode safely to `true`.
        let mut bytes = module_header_prefix();
        bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 string
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(b"x");
        bytes.extend_from_slice(&2u32.to_le_bytes()); // 2 constants
        bytes.extend_from_slice(&[3, 0x02]); // Bool(0x02 -> true)
        bytes.extend_from_slice(&[3, 0xff]); // Bool(0xff -> true)
        bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 function
        bytes.extend_from_slice(&0u32.to_le_bytes()); // name_str
        bytes.extend_from_slice(&1u16.to_le_bytes()); // arity
        // has_rest | strict, then 4 non-canonical bool flags
        bytes.extend_from_slice(&[HAS_REST_BIT | HAS_REST_STRICT_BIT, 0x03, 0x7f, 0x80, 0xff]);
        bytes.extend_from_slice(&4u16.to_le_bytes()); // num_regs
        bytes.extend_from_slice(&1u16.to_le_bytes()); // num_local_cells
        bytes.extend_from_slice(&0u32.to_le_bytes()); // ic_count
        bytes.extend_from_slice(&1u16.to_le_bytes()); // length
        bytes.extend_from_slice(&0u32.to_le_bytes()); // captured_params
        bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 upvalue
        bytes.extend_from_slice(&[0x42, 0x05, 0x00]); // is_local = 0x42 -> true, index = 5
        bytes.extend_from_slice(&0u32.to_le_bytes()); // handlers
        bytes.extend_from_slice(&0u32.to_le_bytes()); // return_handlers
        let rare_bool_code: Vec<u8> = [
            vec![74, 1, 0, 2, 0, 3, 0, 0x05],  // DefineAccessor is_setter=0x05
            vec![95, 4, 0, 0x02],              // Dispose is_async=0x02
            vec![98, 5, 0, 6, 0, 0x77],        // GetIterator is_async=0x77
            vec![104, 7, 0, 8, 0, 0, 0, 0xfd], // ImportModule is_json=1, is_defer=0
        ]
        .concat();
        bytes.extend_from_slice(&4u32.to_le_bytes()); // code_len
        bytes.extend_from_slice(&rare_bool_code);
        bytes.extend_from_slice(&0u32.to_le_bytes()); // source_len
        bytes.extend_from_slice(&0u32.to_le_bytes()); // template_sites
        bytes.extend_from_slice(&1u32.to_le_bytes()); // 1 module_dep
        bytes.extend_from_slice(&[0, 0, 0, 0, 0x99]); // spec = 0, is_json = 0x99 -> true
        bytes.extend_from_slice(&[0; MODULE_RECORD_COUNT_BYTES + MODULE_RECORD_FLAGS_BYTES]); // empty module record

        let decoded = decode_module(&bytes).unwrap();
        assert_eq!(
            decoded.constants,
            vec![ConstValue::Bool(true), ConstValue::Bool(true)]
        );
        let f = &decoded.functions[0];
        assert!(f.has_rest && f.is_arrow && f.is_generator && f.is_async && f.uses_arguments);
        assert!(f.strict);
        assert_eq!(
            f.upvalues,
            vec![UpvalueDesc {
                is_local: true,
                index: 5,
            }]
        );
        assert_eq!(
            f.code,
            vec![
                Instr::DefineAccessor {
                    obj: 1,
                    key: 2,
                    func: 3,
                    is_setter: true,
                },
                Instr::Dispose {
                    reg: 4,
                    is_async: true,
                },
                Instr::GetIterator {
                    dst: 5,
                    src: 6,
                    is_async: true,
                },
                Instr::ImportModule {
                    dst: 7,
                    spec: 8,
                    is_json: true,
                    is_defer: false,
                },
            ]
        );
        assert_eq!(
            decoded.module_deps,
            vec![ModuleDep {
                spec: 0,
                is_json: true,
                is_defer: false,
            }]
        );

        // Verify every widened shape decodes cleanly with 0xFF-filled trailing neighbors so
        // over-wide little-endian loads cannot corrupt adjacent fields.
        let sentinel = Instr::CallMethod {
            dst: 0xffff,
            obj: 0xffff,
            key: 0xffff_ffff,
            args_start: 0xffff,
            argc: 0xffff,
            ic: 0xffff_ffff,
        };
        let shape_samples = [
            Instr::Nop,
            Instr::LoadUndef { dst: 0x1234 },
            Instr::Jump {
                target: 0x1234_5678,
            },
            Instr::Move {
                dst: 0x1234,
                src: 0x5678,
            },
            Instr::Add {
                dst: 0x1234,
                lhs: 0x5678,
                rhs: 0x9abc,
            },
            Instr::LoadConst {
                dst: 0x1234,
                idx: 0x5678_9abc,
            },
            Instr::SetGlobal {
                name: 0x1234_5678,
                src: 0x9abc,
            },
            Instr::LtJumpFalse {
                lhs: 0x1234,
                rhs: 0x5678,
                target: 0x9abc_def0,
            },
            Instr::Call {
                dst: 0x1234,
                callee: 0x5678,
                args_start: 0x9abc,
                argc: 0xdef0,
            },
            Instr::DefineOwnProp {
                obj: 0x1234,
                key: 0x5678_9abc,
                val: 0xdef0,
            },
            Instr::CallKnown {
                dst: 0x1234,
                proto_id: 0x5678_9abc,
                args_start: 0xdef0,
                argc: 0x1357,
            },
            Instr::GetProp {
                dst: 0x1234,
                obj: 0x5678,
                key: 0x9abc_def0,
                ic: 0x1357_9bdf,
            },
            Instr::SetProp {
                obj: 0x1234,
                key: 0x5678_9abc,
                val: 0xdef0,
                ic: 0x1357_9bdf,
            },
            Instr::CallMethod {
                dst: 0x1234,
                obj: 0x5678,
                key: 0x9abc_def0,
                args_start: 0x1357,
                argc: 0x9bdf,
                ic: 0x2468_ace0,
            },
        ];
        for sample in shape_samples {
            assert_module_roundtrip(&module_with_function(empty_tables_function(vec![
                sample, sentinel, sentinel,
            ])));
            assert_module_roundtrip(&module_with_function(empty_tables_function(vec![sample])));
        }
    }

    #[test]
    fn decode_code_tail_boundaries() {
        const PREFIX: Instr = Instr::LoadInt {
            dst: 7,
            imm: -123_456,
        };
        const TAIL_RET: Instr = Instr::Return { val: 42 };

        fn assert_instr_boundaries(sample: Instr) {
            let prefix_bytes = encode_single_instr(PREFIX);
            let encoded = encode_single_instr(sample);
            for rem in 0..=20 {
                // Standalone instruction with exact remaining byte count `rem`.
                let mut buf = Vec::with_capacity(rem);
                if rem < encoded.len() {
                    buf.extend_from_slice(&encoded[..rem]);
                    let mut cur = Reader { rest: &buf };
                    assert_eq!(decode_code(&mut cur, 1), Err(DecodeErr::Eof));
                } else {
                    buf.extend_from_slice(&encoded);
                    buf.resize(rem, 0xff);
                    let mut cur = Reader { rest: &buf };
                    assert_eq!(decode_code(&mut cur, 1), Ok(vec![sample]));
                    assert_eq!(cur.rest.len(), rem - encoded.len());
                }

                // Prefix + sample so the fast loop advances into `sample` with `rem` bytes left.
                let mut prefixed = Vec::with_capacity(prefix_bytes.len() + rem);
                prefixed.extend_from_slice(&prefix_bytes);
                if rem < encoded.len() {
                    prefixed.extend_from_slice(&encoded[..rem]);
                    let mut cur = Reader { rest: &prefixed };
                    assert_eq!(decode_code(&mut cur, 2), Err(DecodeErr::Eof));
                } else {
                    prefixed.extend_from_slice(&encoded);
                    prefixed.resize(prefix_bytes.len() + rem, 0xff);
                    let mut cur = Reader { rest: &prefixed };
                    assert_eq!(decode_code(&mut cur, 2), Ok(vec![PREFIX, sample]));
                    assert_eq!(cur.rest.len(), rem - encoded.len());
                }
            }
        }

        fn assert_wide_then_ret_boundaries(wide: Instr) {
            let prefix_bytes = encode_single_instr(PREFIX);
            let mut pair = encode_single_instr(wide);
            pair.extend_from_slice(&encode_single_instr(TAIL_RET));
            for rem in 0..=20 {
                let mut buf = Vec::with_capacity(prefix_bytes.len() + rem);
                buf.extend_from_slice(&prefix_bytes);
                if rem < pair.len() {
                    buf.extend_from_slice(&pair[..rem]);
                    let mut cur = Reader { rest: &buf };
                    assert_eq!(decode_code(&mut cur, 3), Err(DecodeErr::Eof));
                } else {
                    buf.extend_from_slice(&pair);
                    buf.resize(prefix_bytes.len() + rem, 0xaa);
                    let mut cur = Reader { rest: &buf };
                    assert_eq!(decode_code(&mut cur, 3), Ok(vec![PREFIX, wide, TAIL_RET]));
                    assert_eq!(cur.rest.len(), rem - pair.len());
                }
            }
        }

        fn assert_unknown_opcode_boundaries(bad_op: u8) {
            let prefix_bytes = encode_single_instr(PREFIX);
            for rem in 1..=20 {
                let mut buf = vec![0xffu8; rem];
                buf[0] = bad_op;
                let mut cur = Reader { rest: &buf };
                assert_eq!(
                    decode_code(&mut cur, 1),
                    Err(DecodeErr::UnknownOpcode(bad_op))
                );

                let mut prefixed = prefix_bytes.clone();
                prefixed.extend_from_slice(&buf);
                let mut cur = Reader { rest: &prefixed };
                assert_eq!(
                    decode_code(&mut cur, 2),
                    Err(DecodeErr::UnknownOpcode(bad_op))
                );
            }
        }

        // empty (1)
        assert_instr_boundaries(Instr::Nop);

        assert_instr_boundaries(Instr::CoerceThis);

        // u16 (3)
        assert_instr_boundaries(Instr::Return { val: 0x1234 });

        // u32 (5) & u16x2 (5)
        assert_instr_boundaries(Instr::Jump {
            target: 0x1234_5678,
        });

        assert_instr_boundaries(Instr::Move {
            dst: 0x1234,
            src: 0x5678,
        });

        // u16x3 (7) & u32_u16 (7)
        assert_instr_boundaries(Instr::Add {
            dst: 0x1234,
            lhs: 0x5678,
            rhs: 0x9abc,
        });

        assert_instr_boundaries(Instr::SetGlobal {
            name: 0x1234_5678,
            src: 0x9abc,
        });

        // u16_u32 (7)
        assert_instr_boundaries(Instr::LoadConst {
            dst: 0x1234,
            idx: 0x5678_9abc,
        });

        // u16x2_u32 (9) & u16x4 (9)
        assert_instr_boundaries(Instr::LtJumpFalse {
            lhs: 0x1234,
            rhs: 0x5678,
            target: 0x9abc_def0,
        });

        assert_instr_boundaries(Instr::Call {
            dst: 0x1234,
            callee: 0x5678,
            args_start: 0x9abc,
            argc: 0xdef0,
        });

        // u16_u32_u16 (9)
        assert_instr_boundaries(Instr::DefineOwnProp {
            obj: 0x1234,
            key: 0x5678_9abc,
            val: 0xdef0,
        });

        // u16_u32_u16x2 (11)
        assert_instr_boundaries(Instr::CallKnown {
            dst: 0x1234,
            proto_id: 0x5678_9abc,
            args_start: 0xdef0,
            argc: 0x1357,
        });

        // >11-byte shapes: get_prop (13), set_prop (13), call_method (17)
        assert_instr_boundaries(Instr::GetProp {
            dst: 0x1234,
            obj: 0x5678,
            key: 0x9abc_def0,
            ic: 0x1357_9bdf,
        });

        assert_instr_boundaries(Instr::SetProp {
            obj: 0x1234,
            key: 0x5678_9abc,
            val: 0xdef0,
            ic: 0x1357_9bdf,
        });

        assert_instr_boundaries(Instr::CallMethod {
            dst: 0x1234,
            obj: 0x5678,
            key: 0x9abc_def0,
            args_start: 0x1357,
            argc: 0x9bdf,
            ic: 0x2468_ace0,
        });

        // rare shapes across wire lengths 4, 6, 8, 10, 11, 12, 13
        assert_instr_boundaries(Instr::Dispose {
            reg: 0x1234,
            is_async: true,
        });

        assert_instr_boundaries(Instr::GetIterator {
            dst: 0x1234,
            src: 0x5678,
            is_async: true,
        });

        assert_instr_boundaries(Instr::DefineAccessor {
            obj: 0x1234,
            key: 0x5678,
            func: 0x9abc,
            is_setter: true,
        });

        assert_instr_boundaries(Instr::GetWithBinding {
            dst: 0x1234,
            obj: 0x5678,
            name: 0x9abc_def0,
        });

        assert_instr_boundaries(Instr::NewRegExp {
            dst: 0x1234,
            pattern: 0x5678_9abc,
            flags: 0xdef0_1357,
        });

        assert_instr_boundaries(Instr::DefinePrivate {
            obj: 0x1234,
            brand: 0x5678,
            slot_id: 0x9abc_def0,
            val: 0x1357,
            kind: 2,
        });

        assert_instr_boundaries(Instr::DirectEval {
            dst: 0x1234,
            callee: 0x5678,
            args_start: 0x9abc,
            argc: 0xdef0,
            ctx: 0x1357_9bdf,
        });

        // Wide/rare instruction breaking out of fast loop at `rem` in `11..=16` followed by
        // another instruction decoded in `decode_instr_tail_loop`.
        assert_wide_then_ret_boundaries(Instr::GetProp {
            dst: 1,
            obj: 2,
            key: 3,
            ic: 4,
        });

        assert_wide_then_ret_boundaries(Instr::SetProp {
            obj: 1,
            key: 2,
            val: 3,
            ic: 4,
        });

        assert_wide_then_ret_boundaries(Instr::Dispose {
            reg: 9,
            is_async: false,
        });

        assert_wide_then_ret_boundaries(Instr::DefineAccessor {
            obj: 1,
            key: 2,
            func: 3,
            is_setter: true,
        });

        assert_wide_then_ret_boundaries(Instr::NewRegExp {
            dst: 1,
            pattern: 2,
            flags: 3,
        });

        assert_wide_then_ret_boundaries(Instr::DefinePrivate {
            obj: 1,
            brand: 2,
            slot_id: 3,
            val: 4,
            kind: 1,
        });

        assert_wide_then_ret_boundaries(Instr::DirectEval {
            dst: 1,
            callee: 2,
            args_start: 3,
            argc: 4,
            ctx: 5,
        });

        // Unknown opcodes across every remaining length `0..=20` (fast path and tail path).
        let mut empty_cur = Reader { rest: &[] };
        assert_eq!(decode_code(&mut empty_cur, 1), Err(DecodeErr::Eof));

        assert_unknown_opcode_boundaries(123);

        assert_unknown_opcode_boundaries(124);

        assert_unknown_opcode_boundaries(201);

        assert_unknown_opcode_boundaries(255);
    }
}
