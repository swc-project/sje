//! The SJE command-line interface.
//!
//! Say SJE as one word: \[sɯ.dʑe\] in IPA (Korean: 스제), roughly "suh-jeh"
//! in English with unrounded lips. Do not say "soo-jeh".

mod link;

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

#[cfg(feature = "jit")]
use sje_aot::AotEngine;
use sje_aot::{Triple, emit_script_object_bytes};
use sje_compiler::{
    CompiledModule, compile_module_source, compile_source, decode_module, encode_module,
};
use sje_malloc as _;
use sje_runtime::Heap;
use sje_vm::Vm;

use crate::link::{LinkOptions, link_executable};

/// Selects the output of `build`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EmitKind {
    /// A native executable, linked with the launcher library.
    Exe,
    /// A native object file.
    Obj,
}

/// Selects how `run` and `eval` execute a script.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EngineMode {
    /// Interpret the bytecode in the VM. This mode generates no machine code
    /// at run time.
    Vm,
    /// Compile functions to machine code in memory with Cranelift before
    /// execution, and run the other functions in the VM. Only binaries built
    /// with the `jit` feature have this mode.
    #[cfg(feature = "jit")]
    Jit,
}

fn module_path(path: &str) -> bool {
    matches!(
        Path::new(path).extension().and_then(|e| e.to_str()),
        Some("mjs" | "ts" | "mts")
    )
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let mut profile = false;
    let mut is_module = false;
    let mut engine_mode = EngineMode::Vm;
    let mut positional: Vec<&str> = Vec::new();
    let mut eval_code: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut emit: Option<EmitKind> = None;
    let mut link_options = LinkOptions::default();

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
            "--engine=vm" | "--vm" => engine_mode = EngineMode::Vm,
            "--engine=jit" | "--jit" => {
                #[cfg(feature = "jit")]
                {
                    engine_mode = EngineMode::Jit;
                }
                #[cfg(not(feature = "jit"))]
                {
                    eprintln!(
                        "error: this sje binary was built without the `jit` feature; rebuild it with `--features jit` to use `--engine=jit`"
                    );
                    return ExitCode::FAILURE;
                }
            }
            arg if arg.starts_with("--engine=") => {
                eprintln!(
                    "error: unknown engine `{}`; expected `vm` or `jit`",
                    &arg[9..]
                );
                return ExitCode::FAILURE;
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
            "--emit=exe" => emit = Some(EmitKind::Exe),
            "--emit=obj" => emit = Some(EmitKind::Obj),
            arg if arg.starts_with("--emit=") => {
                eprintln!(
                    "error: unknown output kind `{}`; expected `exe` or `obj`",
                    &arg[7..]
                );
                return ExitCode::FAILURE;
            }
            "--runtime-lib" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing path for --runtime-lib");
                    return ExitCode::FAILURE;
                }
                link_options.runtime_lib = Some(PathBuf::from(&args[i]));
            }
            "--target" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing triple for --target");
                    return ExitCode::FAILURE;
                }
                match args[i].parse::<Triple>() {
                    Ok(triple) => link_options.target = Some(triple),
                    Err(e) => {
                        eprintln!("error: invalid target `{}`: {e}", args[i]);
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--linker" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("error: missing command for --linker");
                    return ExitCode::FAILURE;
                }
                link_options.linker = Some(args[i].clone());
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
        Some("compile" | "build")
            if is_module || positional.get(1).is_some_and(|path| module_path(path)) =>
        {
            eprintln!("error: module input requires `sje run`. Compilation only supports scripts.");
            ExitCode::FAILURE
        }
        Some("compile") => match positional.get(1).copied() {
            Some(path) => {
                let output = out_path.unwrap_or_else(|| {
                    Path::new(path)
                        .with_extension("sjec")
                        .to_string_lossy()
                        .into_owned()
                });
                if same_file(path, &output) {
                    eprintln!("error: bytecode output would overwrite the input");
                    return ExitCode::FAILURE;
                }
                compile_file(path, &output, profile)
            }
            None => {
                eprintln!("error: missing file path for `sje compile`");
                ExitCode::FAILURE
            }
        },
        Some("build") => match positional.get(1).copied() {
            Some(path) => {
                let emit = emit.unwrap_or_else(|| match out_path.as_deref() {
                    Some(out) if has_object_extension(out) => EmitKind::Obj,
                    _ => EmitKind::Exe,
                });
                let output = out_path.unwrap_or_else(|| {
                    let input = Path::new(path);
                    let output = match emit {
                        EmitKind::Obj => input.with_extension("o"),
                        EmitKind::Exe => input.with_extension(env::consts::EXE_EXTENSION),
                    };
                    // On Unix an extensionless executable can have the input name.
                    if output == input {
                        format!("{path}.out")
                    } else {
                        output.to_string_lossy().into_owned()
                    }
                });
                if same_file(path, &output) {
                    eprintln!("error: build output would overwrite the input");
                    return ExitCode::FAILURE;
                }
                build_native(path, &output, emit, &link_options, profile)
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

struct Script<'a> {
    module: CompiledModule,
    filename: &'a str,
}

impl Script<'_> {
    fn prepare(self, heap: &mut Heap) -> Vm {
        let mut vm = Vm::new(self.module, heap);
        if self.filename != "<eval>" {
            let path = std::path::absolute(self.filename).unwrap_or_else(|_| self.filename.into());
            vm.set_script_referrer(path.to_string_lossy());
        }
        vm
    }
}

fn execute_module(
    script: Script<'_>,
    engine_mode: EngineMode,
    profile: bool,
    print_eval: bool,
    t0: Instant,
    frontend_label: &str,
    frontend_ms: f64,
) -> ExitCode {
    match engine_mode {
        EngineMode::Vm => execute_vm(script, profile, print_eval, t0, frontend_label, frontend_ms),
        #[cfg(feature = "jit")]
        EngineMode::Jit => {
            execute_jit(script, profile, print_eval, t0, frontend_label, frontend_ms)
        }
    }
}

fn report_unhandled_rejection(heap: &mut Heap) -> bool {
    let Some(reason) = heap.take_unhandled_rejection() else {
        return false;
    };
    eprintln!(
        "Unhandled promise rejection: {}",
        heap.value_to_string(reason)
    );
    true
}

fn execute_vm(
    script: Script<'_>,
    profile: bool,
    print_eval: bool,
    t0: Instant,
    frontend_label: &str,
    frontend_ms: f64,
) -> ExitCode {
    let mut heap = Heap::new();
    heap.track_rejections();
    let t_exec = Instant::now();
    let mut vm = script.prepare(&mut heap);
    match vm.run(&mut heap) {
        Ok(_) if report_unhandled_rejection(&mut heap) => ExitCode::FAILURE,
        Ok(val) => {
            let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
            if print_eval && !val.is_undefined() {
                println!("{}", heap.format_console_value_invoking(&mut vm, val));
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
            eprintln!("{}", heap.format_uncaught_invoking(&mut vm, &err));
            ExitCode::FAILURE
        }
    }
}

#[cfg(feature = "jit")]
fn execute_jit(
    script: Script<'_>,
    profile: bool,
    print_eval: bool,
    t0: Instant,
    frontend_label: &str,
    frontend_ms: f64,
) -> ExitCode {
    let mut heap = Heap::new();
    heap.track_rejections();
    let t_codegen = Instant::now();
    let engine = match AotEngine::compile(&script.module) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("JIT compilation error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let codegen_ms = t_codegen.elapsed().as_secs_f64() * 1000.0;

    let t_exec = Instant::now();
    let mut vm = script.prepare(&mut heap);
    match engine.execute(&mut vm, &mut heap) {
        Ok(_) if report_unhandled_rejection(&mut heap) => ExitCode::FAILURE,
        Ok(val) => {
            let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
            if print_eval && !val.is_undefined() {
                println!("{}", heap.format_console_value_invoking(&mut vm, val));
            }
            if profile {
                eprintln!(
                    "[sje profile/jit] {frontend_label}: {frontend_ms:.3}ms | codegen: {codegen_ms:.3}ms ({}/{} fns) | exec: {exec_ms:.3}ms | total: {:.3}ms | gc: {}",
                    engine.compiled_count,
                    engine.total_count,
                    t0.elapsed().as_secs_f64() * 1000.0,
                    heap.gc_collections
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{}", heap.format_uncaught_invoking(&mut vm, &err));
            ExitCode::FAILURE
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
        heap.track_rejections();
        let t_exec = Instant::now();
        let mut vm = Vm::new(module, &mut heap);
        return match vm.run_module(&mut heap, filename) {
            Ok(_) if report_unhandled_rejection(&mut heap) => ExitCode::FAILURE,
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
                eprintln!("{}", heap.format_uncaught_invoking(&mut vm, &err));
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
        Script { module, filename },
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
        if force_module {
            eprintln!(
                "error: `--module` requires JavaScript source. Bytecode only supports scripts."
            );
            return ExitCode::FAILURE;
        }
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
        return execute_module(
            Script {
                module,
                filename: path,
            },
            engine_mode,
            profile,
            false,
            t0,
            "load",
            load_ms,
        );
    }

    let source = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{path}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    let is_module = force_module || module_path(path);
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

/// Returns whether `output` names the same file as `input`. Different spellings, such as
/// `a.js` and `./a.js`, an absolute path, a symbolic link or a hard link, name the same file.
fn same_file(input: &str, output: &str) -> bool {
    if Path::new(input) == Path::new(output) {
        return true;
    }
    // An output that does not exist yet cannot be the input.
    if let (Ok(input), Ok(output)) = (fs::canonicalize(input), fs::canonicalize(output)) {
        if input == output {
            return true;
        }
        #[cfg(unix)]
        if let (Ok(input), Ok(output)) = (fs::metadata(input), fs::metadata(output)) {
            use std::os::unix::fs::MetadataExt;
            return input.dev() == output.dev() && input.ino() == output.ino();
        }
    }
    false
}

fn has_object_extension(path: &str) -> bool {
    matches!(
        Path::new(path).extension().and_then(|e| e.to_str()),
        Some("o" | "obj")
    )
}

fn build_native(
    input: &str,
    output: &str,
    emit: EmitKind,
    link_options: &LinkOptions,
    profile: bool,
) -> ExitCode {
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
    // The executable resolves relative dynamic imports from the script path.
    let script_path = std::path::absolute(input).unwrap_or_else(|_| input.into());
    let obj_bytes = emit_script_object_bytes(
        &module,
        obj_name,
        &script_path.to_string_lossy(),
        link_options.target.as_ref(),
    );
    let obj_bytes = match obj_bytes {
        Ok(b) => b,
        Err(e) => {
            eprintln!("AOT build error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let codegen_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let result = match emit {
        EmitKind::Obj => {
            fs::write(output, &obj_bytes).map_err(|e| format!("failed to write `{output}`: {e}"))
        }
        EmitKind::Exe => link_executable(&obj_bytes, Path::new(output), link_options),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    if profile {
        let kind = match emit {
            EmitKind::Obj => "native object",
            EmitKind::Exe => "native executable",
        };
        eprintln!(
            "[sje profile] built {kind} `{input}` -> `{output}` (object: {} bytes) | codegen: {codegen_ms:.3}ms | total: {:.3}ms",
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
        "  sje run <file.js|file.mjs|file.ts|file.mts|file.sjec> [--module] [--engine=vm|jit] [--profile]"
    );
    println!("  sje eval <code> [--module] [--engine=vm|jit] [--profile]");
    println!("  sje -e <code> [--module] [--engine=vm|jit] [--profile]");
    println!("  sje compile <file.js> -o <out.sjec> [--profile]");
    println!(
        "  sje build <file.js> [-o <out>] [--emit=exe|obj] [--target <triple>] [--runtime-lib <path>] [--linker <cmd>] [--profile]"
    );
}
