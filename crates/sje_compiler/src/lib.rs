//! SWC Next frontend, register bytecode IR, AOT optimizer, and `.sjec` serializer for SJE.

pub mod compiler;
pub mod ir;
pub mod optimizer;
pub mod serialize;

pub use compiler::{CompileError, compile_module_source, compile_source};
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

    #[test]
    fn rejects_syntax_errors() {
        let res = compile_source("function ( { }", "bad.js");
        assert!(res.is_err());

        let recovered = compile_source("1 + 2;", "ok.js").unwrap();
        assert_eq!(recovered.functions.len(), 1);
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

    #[test]
    fn elides_redundant_moves_and_dead_instructions() {
        let fn_code = |src: &str| {
            compile_source(src, "elide.js").unwrap().functions[1]
                .code
                .clone()
        };
        let has_move = |code: &[Instr]| code.iter().any(|i| matches!(i, Instr::Move { .. }));

        let code = fn_code("function f(n){let s=0;for(let i=0;i<n;i++)s+=i;return s}");
        assert!(!has_move(&code));
        assert!(matches!(code.last(), Some(Instr::Return { val: 1 })));

        let code = fn_code("function f(x) { x = x + 1; return x; }");
        assert!(!has_move(&code));
        assert_eq!(
            code,
            vec![
                Instr::AddIntImm {
                    dst: 0,
                    lhs: 0,
                    imm: 1
                },
                Instr::Return { val: 0 },
            ]
        );

        let code = fn_code("function f(x) { this.x = x; }");
        assert!(!has_move(&code));

        let code = fn_code("function f(a, i, v) { a[i] = v; return a[i]; }");
        assert!(!has_move(&code));
        assert!(code.iter().any(|i| matches!(
            i,
            Instr::SetElem {
                obj: 0,
                key: 1,
                val: 2
            }
        )));
        assert!(
            code.iter()
                .any(|i| matches!(i, Instr::GetElem { obj: 0, key: 1, .. }))
        );

        let code = fn_code("function f(flag) { if (!flag) return 1; return 2; }");
        assert!(!has_move(&code));
        assert!(!code.iter().any(|i| matches!(i, Instr::Not { .. })));
        assert!(
            code.iter()
                .any(|i| matches!(i, Instr::JumpIfTrue { cond: 0, .. }))
        );

        let code = fn_code("function f(cb) { return cb(); }");
        assert!(!has_move(&code));
        assert!(code.iter().any(|i| matches!(
            i,
            Instr::Call {
                callee: 0,
                argc: 0,
                ..
            }
        )));

        let code = fn_code("function f(cb, x) { return cb(x); }");
        assert!(!has_move(&code));
        assert!(code.iter().any(|i| matches!(
            i,
            Instr::Call {
                callee: 0,
                args_start: 1,
                argc: 1,
                ..
            }
        )));

        let code = fn_code("function f(a, x) { return a.push(x); }");
        assert!(!has_move(&code));
        assert!(code.iter().any(|i| matches!(
            i,
            Instr::CallMethod {
                obj: 0,
                args_start: 1,
                argc: 1,
                ..
            }
        )));

        let code = fn_code("function f(cb, x) { return new cb(x); }");
        assert!(!has_move(&code));
        assert!(code.iter().any(|i| matches!(
            i,
            Instr::Construct {
                callee: 0,
                args_start: 1,
                argc: 1,
                ..
            }
        )));

        let code = fn_code("function f(a, b) { return { a, b }; }");
        assert!(!has_move(&code));
        assert!(
            code.iter()
                .any(|i| matches!(i, Instr::DefineOwnProp { val: 0, .. }))
        );
        assert!(
            code.iter()
                .any(|i| matches!(i, Instr::DefineOwnProp { val: 1, .. }))
        );

        let code = fn_code("function f(x) { return -x + ~x + +x + !x; }");
        assert!(!has_move(&code));
        assert!(code.iter().any(|i| matches!(i, Instr::Neg { src: 0, .. })));
        assert!(
            code.iter()
                .any(|i| matches!(i, Instr::BitNot { src: 0, .. }))
        );
        assert!(
            code.iter()
                .any(|i| matches!(i, Instr::ToNumber { src: 0, .. }))
        );
        assert!(code.iter().any(|i| matches!(i, Instr::Not { src: 0, .. })));

        let code = fn_code("function f(x) { if (x) return 1; }");
        assert!(code.iter().any(|i| matches!(i, Instr::LoadUndef { .. })));
        assert!(matches!(code.last(), Some(Instr::Return { .. })));
    }
}
