use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

/// Builds the static library of `sje_aot_launcher` with the profile of the
/// `sje` binary, once per test process, and returns its path.
pub fn runtime_lib() -> PathBuf {
    let profile_dir = Path::new(env!("CARGO_BIN_EXE_sje")).parent().unwrap();
    let profile = match profile_dir.file_name().unwrap().to_str().unwrap() {
        "debug" => "dev",
        name => name,
    };
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let status = Command::new(cargo)
        .args([
            "build",
            "--locked",
            "-p",
            "sje_aot_launcher",
            "--profile",
            profile,
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .status()
        .unwrap();
    assert!(status.success());
    let lib = profile_dir.join("libsje_aot_launcher.a");
    assert!(lib.is_file());
    lib
}
