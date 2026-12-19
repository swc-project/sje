//! SWC Next frontend, register bytecode IR, AOT optimizer, and `.sjec` serializer for SJE.

pub mod compiler;
pub mod ir;
pub mod optimizer;
pub mod serialize;
mod source;

pub use source::{CompileDiagnostic, FunctionSource, SourcePosition};

pub use compiler::{CompileError, compile_module_source, compile_source, is_typescript_path};
pub use ir::{
    CompiledModule, ConstValue, ExceptionHandler, FunctionProto, Instr, ModuleDep, ReturnHandler,
    UpvalueDesc,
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
        assert_eq!(esm_decoded.functions.len(), esm.functions.len());
        for (a, b) in esm_decoded.functions.iter().zip(esm.functions.iter()) {
            assert_eq!(a.code, b.code);
        }
    }

    fn ts(source: &str) -> Result<CompiledModule, CompileError> {
        compile_module_source(source, "input.ts")
    }

    #[test]
    fn typescript_erasure() {
        let module = ts("import type { Config } from './missing.ts'").unwrap();
        assert!(module.module_deps.is_empty());

        let module = ts("export type { Config } from './missing.ts'").unwrap();
        assert!(module.module_deps.is_empty());

        let module = ts("import { type T, value } from './lib.mts'").unwrap();
        assert_eq!(module.module_deps.len(), 1);
        assert_eq!(
            module.strings[module.module_deps[0].spec as usize],
            "./lib.mts"
        );
        assert!(!module.strings.iter().any(|s| s == "T"));

        let module = ts("export const id = <T>(value: T): T => value!").unwrap();
        assert_eq!(module.functions.last().unwrap().arity, 1);

        let module = ts("export default (42 as const) satisfies number").unwrap();
        assert!(module.is_es_module());
        assert!(
            decode_module(&encode_module(&module))
                .unwrap()
                .is_es_module()
        );

        let module = compile_source("'<module_init>'", "input.js").unwrap();
        assert!(
            !decode_module(&encode_module(&module))
                .unwrap()
                .is_es_module()
        );
    }

    #[test]
    fn typescript_files() {
        let source = "export const value: number = 1";
        assert!(compile_module_source(source, "input.mts").is_ok());
        assert!(compile_module_source(source, "input.mjs").is_err());
        assert!(compile_module_source(source, "input.js").is_err());

        assert!(compile_module_source("declare let x: number", "input.d.ts").is_err());
        assert!(compile_module_source("export {}", "input.d.mts").is_err());
        assert!(compile_module_source("export {}", "input.tsx").is_err());
        assert!(compile_module_source("export {}", "input.cts").is_err());
    }

    #[test]
    fn typescript_positions() {
        let source = "let x: '한😀';\nlet x: number;";
        let err = ts(source).unwrap_err();
        let span = &err.diagnostics[0].span;
        assert_eq!(&source[span.start as usize..span.end as usize], "x");
        assert_eq!(
            err.diagnostics[0].position,
            SourcePosition { line: 2, column: 5 }
        );

        let module = ts("export function f(x: '한😀') { return x + 1 }").unwrap();
        let decoded = decode_module(&encode_module(&module)).unwrap();
        let f = &decoded.functions[1];
        let source = f.source.as_ref().unwrap();
        assert_eq!(&*source.filename, "input.ts");
        let pc = f
            .code
            .iter()
            .position(|i| matches!(i, Instr::AddIntImm { .. }))
            .unwrap();
        assert_eq!(
            source.positions[pc],
            SourcePosition {
                line: 1,
                column: 38
            }
        );
    }

    #[test]
    fn typescript_errors() {
        let err = ts("// config\r\n/*😀*/ enum Mode { Dev }").unwrap_err();
        assert!(err.to_string().contains("input.ts:2:8"));
        assert!(err.message.contains("enum"));

        let err = ts("interface Options {\n  mode: ;\n}").unwrap_err();
        assert!(err.to_string().contains("input.ts:2:"));

        assert!(ts("namespace M { export const x = 1 }").is_err());

        assert!(ts("class C { constructor(public x: number) {} }").is_err());

        assert!(ts("import x = require('x')").is_err());

        assert!(ts("export = 1").is_err());

        assert!(ts("const x = <number>1").is_err());

        assert!(ts("@sealed class C {}").is_err());

        assert!(ts("export default '@scope/name'").is_ok());
    }

    #[test]
    fn rejects_syntax_errors() {
        let res = compile_source("function ( { }", "bad.js");
        assert!(res.is_err());

        let recovered = compile_source("1 + 2;", "ok.js").unwrap();
        assert_eq!(recovered.functions.len(), 1);
    }

    #[test]
    fn source_diagnostics() {
        let err = compile_source("\r\n/*😀*/ const x = ;", "broken.js").unwrap_err();
        assert_eq!(&*err.filename, "broken.js");
        assert_eq!(err.diagnostics[0].span.start, 21);
        assert!(err.to_string().contains("broken.js:2:18"));

        let err = compile_module_source("let x;\nlet x;", "duplicate.mjs").unwrap_err();
        assert_eq!(err.diagnostics[0].span, 11..12);
        assert!(err.to_string().contains("duplicate.mjs:2:5"));

        let err = compile_source("\u{2028}\r  break;", "jump.js").unwrap_err();
        assert!(err.to_string().contains("jump.js:3:3"));
    }

    #[test]
    fn instruction_positions() {
        let module = compile_source(
            "function f(x) {\n  if (x < 1) return x;\n  return x + 2;\n}",
            "f.js",
        )
        .unwrap();
        let func = &module.functions[1];
        let positions = &func.source.as_ref().unwrap().positions;
        assert_eq!(positions.len(), func.code.len());
        let pc = func
            .code
            .iter()
            .position(|i| matches!(i, Instr::LtIntImmJumpFalse { .. }))
            .unwrap();
        assert_eq!(positions[pc], SourcePosition { line: 2, column: 7 });
        let pc = func
            .code
            .iter()
            .position(|i| matches!(i, Instr::AddIntImm { .. }))
            .unwrap();
        assert_eq!(
            positions[pc],
            SourcePosition {
                line: 3,
                column: 10
            }
        );

        let module =
            compile_source("function f(x) {\n  return x - 1;\n  f();\n}", "dead.js").unwrap();
        let func = &module.functions[1];
        let positions = &func.source.as_ref().unwrap().positions;
        assert_eq!(positions.len(), func.code.len());
        assert_eq!(
            positions[0],
            SourcePosition {
                line: 2,
                column: 10
            }
        );
        assert!(positions.iter().all(|p| p.line != 3));
    }

    #[test]
    fn bytecode_source_tables() {
        let mut module =
            compile_module_source("export function f() {\n  throw 1;\n}", "src/dep.mjs").unwrap();
        let bytes = encode_module(&module);
        assert_eq!(&bytes[4..8], &2u32.to_le_bytes());
        let decoded = decode_module(&bytes).unwrap();
        for (before, after) in module.functions.iter().zip(&decoded.functions) {
            assert_eq!(before.source, after.source);
        }
        assert!(decode_module(&bytes[..bytes.len() - 1]).is_err());
        let mut invalid = bytes.clone();
        invalid[bytes.len() - 4..].fill(0);
        assert!(decode_module(&invalid).is_err());

        module.strip_debug();
        let stripped = encode_module(&module);
        assert_eq!(&stripped[4..8], &1u32.to_le_bytes());
        assert!(!stripped.windows(11).any(|w| w == b"src/dep.mjs"));
        let legacy = decode_module(&stripped).unwrap();
        assert!(legacy.functions.iter().all(|f| f.source.is_none()));
        assert_eq!(legacy.functions[1].code, decoded.functions[1].code);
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
                source: None,
                name_str: 0,
                arity: 0,
                has_rest: false,
                is_arrow: false,
                is_generator: false,
                is_async: false,
                uses_arguments: false,
                num_regs: 4,
                num_local_cells: 0,
                captured_params: Vec::new(),
                upvalues: Vec::new(),
                ic_count: 0,
                handlers,
                return_handlers: Vec::new(),
                code,
            }
        }

        let mut no_jump_mod = CompiledModule {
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
