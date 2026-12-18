//! Global memory allocator for SJE binaries and benchmarks.
//!
//! This crate sets [mimalloc](https://github.com/microsoft/mimalloc) v3 as the
//! global allocator. On WebAssembly, the default allocator of Rust stays.
//!
//! A crate links this crate only when its code refers to it. Put this line in
//! each binary crate and each benchmark file:
//!
//! ```ignore
//! use sje_malloc as _;
//! ```
//!
//! Do not depend on this crate from a library crate. The binary or the
//! benchmark selects the allocator, not the library.

#![deny(unsafe_code)]

#[cfg(not(target_family = "wasm"))]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;
