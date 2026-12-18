//! The SJE command-line interface.

use sje_malloc as _;

fn main() {
    let _ = sje_value::JsValue::UNDEFINED;
    println!("sje {}", env!("CARGO_PKG_VERSION"));
}
