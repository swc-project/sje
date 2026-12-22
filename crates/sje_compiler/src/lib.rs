//! SWC Next frontend, register bytecode IR, AOT optimizer, and `.sjec` serializer for SJE.

pub mod compiler;
pub mod ir;
pub mod liveness;
pub mod optimizer;
pub mod serialize;
mod validate;

pub use compiler::{
    CompileError, SourceLocation, compile_direct_eval_source, compile_eval_utf16,
    compile_module_source, compile_source,
};
pub use ir::{
    CompiledModule, ConstValue, DECORATOR_FLAG_STATIC, DECORATOR_KIND_ACCESSOR,
    DECORATOR_KIND_CLASS, DECORATOR_KIND_FIELD, DECORATOR_KIND_GETTER, DECORATOR_KIND_METHOD,
    DECORATOR_KIND_SETTER, DirectEvalContext, EvalBinding, EvalBindingKind, ExceptionHandler,
    FN_NAME_PREFIX_GET, FN_NAME_PREFIX_NONE, FN_NAME_PREFIX_SET, FunctionProto, GlobalDeclarations,
    Instr, METHOD_KIND_GET, METHOD_KIND_METHOD, METHOD_KIND_SET, MODULE_NAME_ALL,
    MODULE_NAME_DEFERRED, ModuleDep, ModuleImportEntry, ModuleIndirectExport, ModuleLocalExport,
    ModuleRecord, ReturnHandler, UpvalueDesc,
};
pub use serialize::{decode_module, encode_module};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_and_optimizes_fibonacci_with_direct_calls() {
        let src =
            "function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\nfib(10);";
        let module = compile_source(src, "fib.js").unwrap();
        assert_eq!(module.functions.len(), 2);

        let fib = &module.functions[1];
        assert!(
            fib.code
                .iter()
                .any(|i| matches!(i, Instr::LtIntImmJumpFalse { imm: 2, .. }))
        );
        assert!(
            fib.code
                .iter()
                .any(|i| matches!(i, Instr::SubIntImm { imm: 1, .. }))
        );
        assert!(
            fib.code
                .iter()
                .any(|i| matches!(i, Instr::CallKnown { proto_id: 1, .. }))
        );
        assert_eq!(fib.num_local_cells, 0);
    }

    #[test]
    fn detects_captured_closure_variables() {
        let src = "function make(x) { let count = x; return () => { count += 1; return count; }; }";
        let module = compile_source(src, "closure.js").unwrap();
        assert_eq!(module.functions.len(), 3);
        assert!(module.functions[1].num_local_cells >= 1);
        assert_eq!(module.functions[2].upvalues.len(), 1);
    }

    #[test]
    fn sjec_binary_roundtrip() {
        assert!(std::mem::size_of::<Instr>() <= 20);

        let src = "function sum(n) { let s = 0; for (let i = 0; i < n; i++) s += i; return s; }\nfunction* gen() { try { yield 1; } finally { yield 2; } }\nsum(100);";
        let module = compile_source(src, "sum.js").unwrap();
        let bytes = encode_module(&module);
        let decoded = decode_module(&bytes).unwrap();
        assert_eq!(decoded.strings, module.strings);
        assert_eq!(decoded.functions.len(), module.functions.len());
        assert_eq!(decoded.functions[1].code, module.functions[1].code);
        assert!(!module.functions[2].return_handlers.is_empty());
        assert_eq!(
            decoded.functions[2].return_handlers,
            module.functions[2].return_handlers
        );

        let literal = compile_source(r"('\ud800a')", "literal.js").unwrap();
        let decoded = decode_module(&encode_module(&literal)).unwrap();
        assert_eq!(decoded.constants, literal.constants);
        let ConstValue::Utf16(index) = decoded.constants[0] else {
            panic!()
        };
        assert_eq!(decoded.strings[index as usize], "d8000061");

        let mut invalid = decoded;
        invalid.strings[index as usize] = "zzzz".to_owned();
        assert!(decode_module(&encode_module(&invalid)).is_err());

        let source = [u16::from(b'/'), 0xd800, u16::from(b'/')];
        let re = compile_eval_utf16(&source, "eval.js", &DirectEvalContext::default()).unwrap();
        let decoded = decode_module(&encode_module(&re)).unwrap();
        assert_eq!(decoded.functions[0].code, re.functions[0].code);
        assert_eq!(decoded.constants, re.constants);

        let tpl_src = "function tag(s) { return s; }\ntag`a\\nb${1}c`;\n{ using r = null; }";
        let tpl_mod = compile_source(tpl_src, "tpl.js").unwrap();
        let tpl_decoded = decode_module(&encode_module(&tpl_mod)).unwrap();
        assert_eq!(tpl_decoded.template_sites, tpl_mod.template_sites);
        assert_eq!(tpl_decoded.functions[0].code, tpl_mod.functions[0].code);

        let mod_src = "export * from './a.mjs'; export { x as y } from './b.mjs';";
        let esm = compile_module_source(mod_src, "barrel.mjs").unwrap();
        let esm_bytes = encode_module(&esm);
        let esm_decoded = decode_module(&esm_bytes).unwrap();
        assert_eq!(esm_decoded.strings, esm.strings);
        assert_eq!(esm_decoded.module_deps, esm.module_deps);
        assert_eq!(esm_decoded.module_record, esm.module_record);
        assert_eq!(esm_decoded.functions.len(), esm.functions.len());
        for (a, b) in esm_decoded.functions.iter().zip(esm.functions.iter()) {
            assert_eq!(a.code, b.code);
        }
    }

    /// Returns the module record of `src` as `(kind, export or import name, request or local
    /// name, import name)` strings, where `*` is a namespace or all exports, and `defer *` is a
    /// deferred namespace.
    fn module_record_entries(src: &str) -> Vec<String> {
        let module = compile_module_source(src, "m.mjs").unwrap();
        let name = |idx: u32| match idx {
            MODULE_NAME_ALL => "*",
            MODULE_NAME_DEFERRED => "defer *",
            idx => module.strings[idx as usize].as_str(),
        };
        let record = &module.module_record;
        let mut out = Vec::new();
        for e in &record.imports {
            out.push(format!(
                "import {} from {}",
                name(e.import_name),
                name(e.request)
            ));
        }
        for e in &record.local_exports {
            out.push(format!(
                "local {} as {}",
                name(e.local_name),
                name(e.export_name)
            ));
        }
        for e in &record.indirect_exports {
            out.push(format!(
                "indirect {} from {} as {}",
                name(e.import_name),
                name(e.request),
                name(e.export_name)
            ));
        }
        for &r in &record.star_exports {
            out.push(format!("star {}", name(r)));
        }
        out
    }

    #[test]
    fn module_records() {
        let entries =
            module_record_entries("import d, { a as b } from 'x'; import * as ns from 'y';");
        assert_eq!(
            entries,
            [
                "import default from x",
                "import a from x",
                "import * from y"
            ]
        );

        let entries = module_record_entries("export let [p, q] = []; export function f() {}");
        assert_eq!(entries, ["local p as p", "local q as q", "local f as f"]);

        let entries = module_record_entries("export default 1;");
        assert_eq!(entries, ["local *default* as default"]);

        let entries = module_record_entries("export default class C {}");
        assert_eq!(entries, ["local C as default"]);

        let entries = module_record_entries("let v; export { v as 'w' };");
        assert_eq!(entries, ["local v as w"]);

        let entries = module_record_entries("export { b as c }; import { a as b } from 'x';");
        assert_eq!(entries, ["import a from x", "indirect a from x as c"]);

        let entries = module_record_entries("import * as ns from 'x'; export { ns };");
        assert_eq!(entries, ["import * from x", "indirect * from x as ns"]);

        let entries = module_record_entries("import defer * as ns from 'x'; export { ns };");
        assert_eq!(
            entries,
            ["import defer * from x", "indirect defer * from x as ns"]
        );

        let entries = module_record_entries("export { a as b } from 'x';");
        assert_eq!(entries, ["indirect a from x as b"]);

        let entries = module_record_entries("export * as ns from 'x';");
        assert_eq!(entries, ["indirect * from x as ns"]);

        let entries = module_record_entries("export * from 'x';");
        assert_eq!(entries, ["star x"]);

        let entries = module_record_entries("let a = 1;");
        assert!(entries.is_empty());

        let tla = |src| {
            compile_module_source(src, "m.mjs")
                .unwrap()
                .module_record
                .has_top_level_await
        };
        assert!(tla("throw 1; await 0;"));
        assert!(tla("await using r = null;"));
        assert!(!tla("async function f() { await 0; }"));
    }

    #[test]
    fn rejects_syntax_errors() {
        let res = compile_source("function ( { }", "bad.js");
        assert!(res.is_err());

        let recovered = compile_source("1 + 2;", "ok.js").unwrap();
        assert_eq!(recovered.functions.len(), 1);
    }

    #[test]
    fn rejects_unsupported_decorators() {
        assert!(compile_source("function d() {} class A { @d m() {} }", "ok.js").is_ok());

        assert!(compile_source("function d() {} class A { @d #m() {} }", "bad.js").is_err());

        assert!(compile_source("function d() {} class A { @d static #f = 1; }", "bad.js").is_err());

        assert!(
            compile_source("function d() {} class A { @d accessor #x = 1; }", "bad.js").is_err()
        );

        assert!(compile_source("function d() {} class A { @d accessor x = 1; }", "ok.js").is_ok());

        assert!(compile_source("class A { accessor x = 1; }", "ok.js").is_ok());
    }

    #[test]
    fn deduplicates_constant_pool_with_bit_exact_floats() {
        let str_mod = compile_source("const a = 'dup'; const b = 'dup';", "str.js").unwrap();
        assert_eq!(str_mod.constants.len(), 1);

        let zero_mod =
            compile_source("const a = 0.0; const b = -0.0; const c = -0.0;", "z.js").unwrap();
        let float_bits: Vec<u64> = zero_mod
            .constants
            .iter()
            .filter_map(|c| match *c {
                ConstValue::Float(f) => Some(f.to_bits()),
                _ => None,
            })
            .collect();
        assert_eq!(float_bits, vec![(-0.0_f64).to_bits()]);

        let float_mod =
            compile_source("const a = 1.5; const b = 1.5; const c = 2.5;", "f.js").unwrap();
        assert_eq!(float_mod.constants.len(), 2);

        let many_mod = compile_source(
            "const a = ['c0','c1','c2','c3','c4','c5','c6','c7','c8','c9','c10','c11','c12','c13','c14','c15','c16','c17','c0','c17'];",
            "many.js",
        )
        .unwrap();
        assert_eq!(many_mod.constants.len(), 18);
    }

    #[test]
    fn optimizes_small_and_large_functions_in_place() {
        fn make_proto(code: Vec<Instr>, handlers: Vec<ExceptionHandler>) -> FunctionProto {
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
                num_regs: 4,
                num_local_cells: 0,
                captured_params: Vec::new(),
                upvalues: Vec::new(),
                ic_count: 0,
                handlers,
                return_handlers: Vec::new(),
                source: Default::default(),
                code,
            }
        }

        let mut no_jump_mod = CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: vec![make_proto(
                vec![
                    Instr::Move { dst: 0, src: 0 },
                    Instr::LoadInt { dst: 1, imm: 3 },
                    Instr::Add {
                        dst: 0,
                        lhs: 0,
                        rhs: 1,
                    },
                    Instr::Return { val: 0 },
                    Instr::LoadInt { dst: 2, imm: 99 },
                ],
                Vec::new(),
            )],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        };
        optimizer::optimize_module(&mut no_jump_mod);
        assert_eq!(
            no_jump_mod.functions[0].code,
            vec![
                Instr::AddIntImm {
                    dst: 0,
                    lhs: 0,
                    imm: 3
                },
                Instr::Return { val: 0 },
            ]
        );

        let mut large_code = Vec::with_capacity(320);
        for _ in 0..140 {
            large_code.push(Instr::LoadInt { dst: 1, imm: 1 });
            large_code.push(Instr::Add {
                dst: 0,
                lhs: 0,
                rhs: 1,
            });
        }
        let target_pc = large_code.len() as u32 + 2;
        large_code.push(Instr::Jump { target: target_pc });
        large_code.push(Instr::LoadInt { dst: 2, imm: 7 });
        large_code.push(Instr::Return { val: 0 });
        let handler = ExceptionHandler {
            try_start: 0,
            try_end: target_pc,
            catch_pc: target_pc,
            catch_reg: 3,
        };
        let mut large_mod = CompiledModule {
            source: Default::default(),
            module_record: Default::default(),
            strings: Vec::new(),
            constants: Vec::new(),
            functions: vec![make_proto(large_code, vec![handler])],
            template_sites: Vec::new(),
            module_deps: Vec::new(),
        };
        optimizer::optimize_module(&mut large_mod);
        assert_eq!(large_mod.functions[0].code.len(), 142);
        assert_eq!(
            large_mod.functions[0].code[140],
            Instr::Jump { target: 141 }
        );
        assert_eq!(large_mod.functions[0].handlers[0].try_end, 141);
        assert_eq!(large_mod.functions[0].handlers[0].catch_pc, 141);
    }
}
