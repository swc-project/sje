//! Program entry point of native executables that `sje build` links.
//!
//! `sje build` links the native object file of a script with the static
//! library of this crate. The library defines the C `main` function, which
//! runs the `sje_aot_module` descriptor of the object file with
//! [`run_linked_module_in_heap`]. The library also contains `sje_aot_rt`, the
//! SJE runtime, and the global allocator.

use std::{
    ffi::{c_char, c_int},
    io::Write,
};

use sje_aot_rt::{LinkedModule, run_linked_module_in_heap};
use sje_malloc as _;
use sje_runtime::{ExecutionLimits, Heap};

unsafe extern "C" {
    /// Descriptor that the native object file of the script defines. Its name
    /// is `sje_aot_rt::LINKED_MODULE_SYMBOL`.
    static sje_aot_module: LinkedModule;
}

/// Runs the linked script. Returns `0` on success and `1` when the script
/// throws an uncaught exception.
#[unsafe(no_mangle)]
pub extern "C" fn main(_argc: c_int, _argv: *const *const c_char) -> c_int {
    // SAFETY: `sje build` links this library only with an object file that
    // `sje_aot` emitted for the same target, which defines the descriptor.
    let mut heap = Heap::with_limits(ExecutionLimits::default());
    let result = unsafe { run_linked_module_in_heap(&sje_aot_module, &mut heap) };
    let code = match result {
        Ok(_) => {
            if let Some(reason) = heap.take_unhandled_rejection() {
                eprintln!(
                    "Unhandled promise rejection: {}",
                    heap.value_to_string(reason)
                );
                1
            } else {
                0
            }
        }
        Err(err) => {
            eprintln!("{}", heap.format_uncaught(&err));
            1
        }
    };
    // The C runtime calls `exit` after `main` returns, which does not flush
    // the buffer of the standard output of Rust.
    let _ = std::io::stdout().flush();
    code
}
