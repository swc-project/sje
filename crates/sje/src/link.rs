//! Linking of native object files into executables.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

use target_lexicon::{OperatingSystem, Triple, Vendor};

/// File name of the static library of `sje_aot_launcher`.
const LAUNCHER_LIB: &str = "libsje_aot_launcher.a";

/// Environment variable that sets the path of the launcher library when
/// `--runtime-lib` is not given.
const RUNTIME_LIB_ENV: &str = "SJE_RUNTIME_LIB";

/// Options for [`link_executable`].
#[derive(Default)]
pub struct LinkOptions {
    /// Path of the static library of `sje_aot_launcher`.
    pub runtime_lib: Option<PathBuf>,
    /// Linker driver command, split at whitespace into the program and its
    /// first arguments. The default is `$CC`, or `cc`.
    pub linker: Option<String>,
    /// Target of the executable. `None` selects the host.
    pub target: Option<Triple>,
}

/// Links the native object file `object` with the launcher library into the
/// executable `output`.
pub fn link_executable(object: &[u8], output: &Path, options: &LinkOptions) -> Result<(), String> {
    let host = Triple::host();
    let target = options.target.as_ref().unwrap_or(&host);
    let system_args = system_link_args(target)?;
    let runtime_lib = find_runtime_lib(options, *target == host)?;
    let linker = options
        .linker
        .clone()
        .or_else(|| env::var("CC").ok())
        .filter(|cc| !cc.trim().is_empty())
        .unwrap_or_else(|| "cc".to_owned());
    let mut linker_words = linker.split_whitespace();
    let program = linker_words.next().unwrap_or("cc");

    let mut object_path = output.as_os_str().to_owned();
    object_path.push(".sje-link.o");
    let object_path = PathBuf::from(object_path);
    let mut file = fs::File::create_new(&object_path)
        .map_err(|e| format!("failed to create `{}`: {e}", object_path.display()))?;
    if let Err(e) = std::io::Write::write_all(&mut file, object) {
        let _ = fs::remove_file(&object_path);
        return Err(format!("failed to write `{}`: {e}", object_path.display()));
    }
    drop(file);

    let mut command = Command::new(program);
    command
        .args(linker_words)
        .arg(&object_path)
        .arg(&runtime_lib)
        .arg("-o")
        .arg(output)
        .args(system_args);
    let result = command.output();
    let _ = fs::remove_file(&object_path);
    let out = result.map_err(|e| format!("failed to run the linker `{linker}`: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "the linker `{linker}` failed with {}:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim_end()
        ));
    }
    Ok(())
}

/// Returns the launcher library path from the options, from
/// [`RUNTIME_LIB_ENV`], or from the directory of the running `sje` binary.
///
/// The library next to the binary is for the host, so a build for another
/// target must name the library explicitly.
fn find_runtime_lib(options: &LinkOptions, host_target: bool) -> Result<PathBuf, String> {
    if let Some(path) = &options.runtime_lib {
        return existing_file(path.clone());
    }
    if let Some(path) = env::var_os(RUNTIME_LIB_ENV).filter(|p| !p.is_empty()) {
        return existing_file(PathBuf::from(path));
    }
    if !host_target {
        return Err(format!(
            "linking for another target needs the runtime library of that target; build it with `cargo build -p sje_aot_launcher --target <triple>`, and pass `--runtime-lib <path>` or set `{RUNTIME_LIB_ENV}`"
        ));
    }
    let dir = env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    if let Some(path) = dir.map(|dir| dir.join(LAUNCHER_LIB))
        && path.is_file()
    {
        return Ok(path);
    }
    Err(format!(
        "cannot find `{LAUNCHER_LIB}` next to the `sje` binary; build it with `cargo build -p sje_aot_launcher` (use the same profile as `sje`), or pass `--runtime-lib <path>` or set `{RUNTIME_LIB_ENV}`"
    ))
}

fn existing_file(path: PathBuf) -> Result<PathBuf, String> {
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!(
            "the runtime library `{}` does not exist",
            path.display()
        ))
    }
}

/// Returns the linker arguments for the system libraries that the launcher
/// library needs on `target`, from `rustc --print native-static-libs`, and for
/// removing unused sections.
fn system_link_args(target: &Triple) -> Result<&'static [&'static str], String> {
    if target.vendor == Vendor::Apple {
        // The compiler driver links libSystem.
        Ok(&["-Wl,-dead_strip"])
    } else if target.operating_system == OperatingSystem::Linux {
        Ok(&[
            "-Wl,--gc-sections",
            "-lgcc_s",
            "-lutil",
            "-lrt",
            "-lpthread",
            "-lm",
            "-ldl",
            "-lc",
        ])
    } else {
        Err(format!(
            "linking executables for `{target}` is not supported; use `--emit=obj` to write the object file"
        ))
    }
}
