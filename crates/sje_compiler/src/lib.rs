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
    }
}
