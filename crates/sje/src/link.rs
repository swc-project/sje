//! Linking of native object files into executables.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

/// File name of the static library of `sje_aot_launcher`.
const LAUNCHER_LIB: &str = if cfg!(windows) {
    "sje_aot_launcher.lib"
} else {
    "libsje_aot_launcher.a"
};

/// Environment variable that sets the path of the launcher library when
/// `--runtime-lib` is not given.
const RUNTIME_LIB_ENV: &str = "SJE_RUNTIME_LIB";

/// Options for [`link_executable`].
#[derive(Default)]
pub struct LinkOptions {
    /// Path of the static library of `sje_aot_launcher`.
    pub runtime_lib: Option<PathBuf>,
    /// Linker driver command. The default is `$CC`, or `cc`.
    pub linker: Option<String>,
}

/// Links the native object file `object` with the launcher library into the
/// executable `output`.
pub fn link_executable(object: &[u8], output: &Path, options: &LinkOptions) -> Result<(), String> {
    if cfg!(windows) {
        return Err(
            "linking executables is not supported on Windows; use `--emit=obj` to write the object file"
                .to_owned(),
        );
    }
    let runtime_lib = find_runtime_lib(options)?;
    let linker = options
        .linker
        .clone()
        .or_else(|| env::var("CC").ok().filter(|cc| !cc.is_empty()))
        .unwrap_or_else(|| "cc".to_owned());

    let mut object_path = output.as_os_str().to_owned();
    object_path.push(".sje-link.o");
    let object_path = PathBuf::from(object_path);
    fs::write(&object_path, object)
        .map_err(|e| format!("failed to write `{}`: {e}", object_path.display()))?;

    let mut command = Command::new(&linker);
    command
        .arg(&object_path)
        .arg(&runtime_lib)
        .arg("-o")
        .arg(output)
        .args(system_link_args());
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
fn find_runtime_lib(options: &LinkOptions) -> Result<PathBuf, String> {
    if let Some(path) = &options.runtime_lib {
        return existing_file(path.clone());
    }
    if let Some(path) = env::var_os(RUNTIME_LIB_ENV).filter(|p| !p.is_empty()) {
        return existing_file(PathBuf::from(path));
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
/// library needs, from `rustc --print native-static-libs`, and for removing
/// unused sections.
fn system_link_args() -> &'static [&'static str] {
    if cfg!(target_vendor = "apple") {
        // The compiler driver links libSystem.
        &["-Wl,-dead_strip"]
    } else {
        &[
            "-Wl,--gc-sections",
            "-lgcc_s",
            "-lutil",
            "-lrt",
            "-lpthread",
            "-lm",
            "-ldl",
            "-lc",
        ]
    }
}
