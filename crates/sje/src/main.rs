//! The SJE command-line interface.

use std::{env, fs, path::Path, process::ExitCode, time::Instant};

use sje_compiler::{compile_source, decode_module, encode_module};
use sje_malloc as _;
use sje_runtime::Heap;
use sje_vm::Vm;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let mut profile = false;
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
        return run_source(&code, "<eval>", profile, true);
    }

    match positional.first().copied() {
        Some("run") => match positional.get(1).copied() {
            Some(path) => run_file(path, profile),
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
        Some(path) => run_file(path, profile),
        None => {
            print_usage();
            ExitCode::SUCCESS
        }
    }
}

fn run_source(source: &str, filename: &str, profile: bool, print_eval: bool) -> ExitCode {
    let t0 = Instant::now();
    let module = match compile_source(source, filename) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut heap = Heap::new();
    let mut vm = Vm::new(module, &mut heap);
    match vm.run(&mut heap) {
        Ok(val) => {
            let exec_ms = t1.elapsed().as_secs_f64() * 1000.0;
            if print_eval && !val.is_undefined() {
                println!("{}", heap.format_console_value(val, 0));
            }
            if profile {
                eprintln!(
                    "[sje profile] compile: {compile_ms:.3}ms | exec: {exec_ms:.3}ms | total: {:.3}ms | gc: {}",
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

fn run_file(path: &str, profile: bool) -> ExitCode {
    let t0 = Instant::now();
    if Path::new(path).extension().and_then(|e| e.to_str()) == Some("sjec") {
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
        let t1 = Instant::now();
        let mut heap = Heap::new();
        let mut vm = Vm::new(module, &mut heap);
        return match vm.run(&mut heap) {
            Ok(_) => {
                let exec_ms = t1.elapsed().as_secs_f64() * 1000.0;
                if profile {
                    eprintln!(
                        "[sje profile] load(.sjec): {load_ms:.3}ms | exec: {exec_ms:.3}ms | total: {:.3}ms | gc: {}",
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

    let source = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_source(&source, path, profile, false)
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

fn print_usage() {
    println!("sje {}", env!("CARGO_PKG_VERSION"));
    println!();
    println!("Usage:");
    println!("  sje run <file.js|file.sjec> [--profile]");
    println!("  sje eval <code> [--profile]");
    println!("  sje -e <code> [--profile]");
    println!("  sje compile <file.js> -o <out.sjec> [--profile]");
}
