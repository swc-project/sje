//! The SJE command-line interface.
//!
//! Say SJE as one word: \[sɯ.dʑe\] in IPA (Korean: 스제), roughly "suh-jeh"
//! in English with unrounded lips. Do not say "soo-jeh".

use std::{env, fs, path::Path, process::ExitCode, time::Instant};

use sje_aot::{AotEngine, emit_object_bytes};
use sje_compiler::{
    CompiledModule, compile_module_source, compile_source, decode_module, encode_module,
};
use sje_malloc as _;
use sje_runtime::Heap;
use sje_vm::Vm;

#[derive(Clone, Copy, PartialEq, Eq)]
enum EngineMode {
    Auto,
    Aot,
    Vm,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let mut profile = false;
    let mut is_module = false;
    let mut engine_mode = EngineMode::Auto;
    let mut positional: Vec<&str> = Vec::new();
    let mut eval_code: Option<String> = None;
    let mut out_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            "-v" | "--version" => {
                println!("sje {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--profile" => {
                profile = true;
            }
            "--module" => {
                is_module = true;
            }
            "--engine=aot" | "--aot" => engine_mode = EngineMode::Aot,
            "--engine=vm" | "--vm" => engine_mode = EngineMode::Vm,
            "--engine=auto" => engine_mode = EngineMode::Auto,
            "-e" | "--eval" | "eval" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing code argument for eval");
                    return ExitCode::FAILURE;
                }
                eval_code = Some(args[i].clone());
            }
            "-o" | "--out" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing output path for -o");
                    return ExitCode::FAILURE;
                }
                out_path = Some(args[i].clone());
            }
            arg => positional.push(arg),
        }
        i += 1;
    }

    if let Some(code) = eval_code {
        return run_source(&code, "<eval>", engine_mode, profile, true, is_module);
    }

    match positional.first().copied() {
        Some("run") => match positional.get(1).copied() {
            Some(path) => run_file(path, engine_mode, profile, is_module),
            None => {
                eprintln!("error: missing file path for `sje run`");
                ExitCode::FAILURE
            }
        },
        Some("compile") => match positional.get(1).copied() {
            Some(path) => {
                let output = out_path.unwrap_or_else(|| format!("{path}c"));
                compile_file(path, &output, profile)
            }
            None => {
                eprintln!("error: missing file path for `sje compile`");
                ExitCode::FAILURE
            }
        },
        Some("build") => match positional.get(1).copied() {
            Some(path) => {
                let output = out_path.unwrap_or_else(|| {
                    Path::new(path)
                        .with_extension("o")
                        .to_string_lossy()
                        .into_owned()
                });
                build_object_file(path, &output, profile)
            }
            None => {
                eprintln!("error: missing file path for `sje build`");
                ExitCode::FAILURE
            }
        },
        Some(path) => run_file(path, engine_mode, profile, is_module),
        None => {
            print_usage();
            ExitCode::SUCCESS
        }
    }
}

fn execute_module(
    module: CompiledModule,
    engine_mode: EngineMode,
    profile: bool,
    print_eval: bool,
    t0: Instant,
    frontend_label: &str,
    frontend_ms: f64,
) -> ExitCode {
    let mut heap = Heap::new();

    match engine_mode {
        EngineMode::Vm => {
            let t_exec = Instant::now();
            let mut vm = Vm::new(module, &mut heap);
            match vm.run(&mut heap) {
                Ok(val) => {
                    let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                    if print_eval && !val.is_undefined() {
                        println!("{}", heap.format_console_value(val, 0));
                    }
                    if profile {
                        eprintln!(
                            "[sje profile/vm] {frontend_label}: {frontend_ms:.3}ms | exec: {exec_ms:.3}ms | total: {:.3}ms | gc: {}",
                            t0.elapsed().as_secs_f64() * 1000.0,
                            heap.gc_collections
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("{err}");
                    ExitCode::FAILURE
                }
            }
        }
        EngineMode::Auto | EngineMode::Aot => {
            let t_aot = Instant::now();
            let engine = match AotEngine::compile(&module) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("AOT compilation error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let aot_ms = t_aot.elapsed().as_secs_f64() * 1000.0;

            let t_exec = Instant::now();
            let mut vm = Vm::new(module, &mut heap);
            match engine.execute(&mut vm, &mut heap) {
                Ok(val) => {
                    let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                    if print_eval && !val.is_undefined() {
                        println!("{}", heap.format_console_value(val, 0));
                    }
                    if profile {
                        eprintln!(
                            "[sje profile/aot] {frontend_label}: {frontend_ms:.3}ms | codegen: {aot_ms:.3}ms ({}/{} fns) | exec: {exec_ms:.3}ms | total: {:.3}ms | gc: {}",
                            engine.compiled_count,
                            engine.total_count,
                            t0.elapsed().as_secs_f64() * 1000.0,
                            heap.gc_collections
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("{err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

fn run_source(
    source: &str,
    filename: &str,
    engine_mode: EngineMode,
    profile: bool,
    print_eval: bool,
    is_module: bool,
) -> ExitCode {
    let t0 = Instant::now();
    if is_module {
        let module = match compile_module_source(source, filename) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
        let frontend_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut heap = Heap::new();
        let t_exec = Instant::now();
        let mut vm = Vm::new(module, &mut heap);
        return match vm.run_module(&mut heap, filename) {
            Ok(_) => {
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                if profile {
                    eprintln!(
                        "[sje profile/esm] compile: {frontend_ms:.3}ms | exec: {exec_ms:.3}ms | total: {:.3}ms | gc: {}",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        heap.gc_collections
                    );
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("{err}");
                ExitCode::FAILURE
            }
        };
    }
    let module = match compile_source(source, filename) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let frontend_ms = t0.elapsed().as_secs_f64() * 1000.0;
    execute_module(
        module,
        engine_mode,
        profile,
        print_eval,
        t0,
        "compile",
        frontend_ms,
    )
}

fn run_file(path: &str, engine_mode: EngineMode, profile: bool, force_module: bool) -> ExitCode {
    let t0 = Instant::now();
    let ext = Path::new(path).extension().and_then(|e| e.to_str());
    if ext == Some("sjec") {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: failed to read `{path}`: {e}");
                return ExitCode::FAILURE;
            }
        };
        let module = match decode_module(&bytes) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("error: failed to decode `{path}`: {e}");
                return ExitCode::FAILURE;
            }
        };
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        return execute_module(module, engine_mode, profile, false, t0, "load", load_ms);
    }

    let source = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let is_module = force_module || ext == Some("mjs");
    run_source(&source, path, engine_mode, profile, false, is_module)
}

fn compile_file(input: &str, output: &str, profile: bool) -> ExitCode {
    let t0 = Instant::now();
    let source = match fs::read_to_string(input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{input}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let module = match compile_source(&source, input) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let bytes = encode_module(&module);
    if let Err(e) = fs::write(output, &bytes) {
        eprintln!("error: failed to write `{output}`: {e}");
        return ExitCode::FAILURE;
    }
    if profile {
        eprintln!(
            "[sje profile] compiled `{input}` -> `{output}` ({} bytes) in {:.3}ms",
            bytes.len(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    ExitCode::SUCCESS
}

fn build_object_file(input: &str, output: &str, profile: bool) -> ExitCode {
    let t0 = Instant::now();
    let source = match fs::read_to_string(input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{input}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let module = match compile_source(&source, input) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let obj_name = Path::new(input)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("sje_module");
    let obj_bytes = match emit_object_bytes(&module, obj_name) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("AOT build error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = fs::write(output, &obj_bytes) {
        eprintln!("error: failed to write `{output}`: {e}");
        return ExitCode::FAILURE;
    }
    if profile {
        eprintln!(
            "[sje profile] built native object `{input}` -> `{output}` ({} bytes) in {:.3}ms",
            obj_bytes.len(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }
    ExitCode::SUCCESS
}

fn print_usage() {
    println!("sje {}", env!("CARGO_PKG_VERSION"));
    println!();
    println!("Usage:");
    println!(
        "  sje run <file.js|file.mjs|file.sjec> [--module] [--engine=auto|aot|vm] [--profile]"
    );
    println!("  sje eval <code> [--module] [--engine=auto|aot|vm] [--profile]");
    println!("  sje -e <code> [--module] [--engine=auto|aot|vm] [--profile]");
    println!("  sje compile <file.js> -o <out.sjec> [--profile]");
    println!("  sje build <file.js> -o <out.o> [--profile]");
}
